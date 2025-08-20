import asyncio, json, os, time
from collections import deque
from datetime import datetime, timedelta

class GeminiKeyManager:
    """
    Rotates Gemini API keys and enforces soft rate limits to avoid 429s.
    - Round-robin across keys
    - Token-bucket style per-minute guard (soft)
    - Daily cap with buffer (soft)
    - Cooldown on 429 RetryInfo / RESOURCE_EXHAUSTED
    - Marks invalid keys on 401/403
    - Persists usage in key_usage.json (optional durability across runs)
    """
    def __init__(self, path="APIkeys.json", per_minute=12, per_day=45, usage_state_path="key_usage.json"):
        self.path = path
        self.usage_state_path = usage_state_path
        self.lock = asyncio.Lock()
        self.ptr = 0
        self.cooldowns = {}          # key -> timestamp (float)
        self.invalid = set()         # keys that returned 401/403
        self.exhausted_until = {}    # key -> timestamp end-of-day when daily quota hit
        self.minute_windows = {}     # key -> deque of request timestamps (seconds)
        self.daily_counts = {}       # key -> (date_str, count)
        self.per_minute = per_minute
        self.per_day = per_day
        self._load_keys()
        self._load_usage_state()

    def _load_keys(self):
        if not os.path.exists(self.path):
            raise FileNotFoundError(f"{self.path} not found")
        data = json.load(open(self.path))
        keys = data.get("keys", [])
        limits = data.get("limits", {})
        if limits:
            self.per_minute = int(limits.get("per_minute", self.per_minute))
            self.per_day = int(limits.get("per_day", self.per_day))
        if not keys:
            raise ValueError("APIkeys.json has no 'keys'")
        self.keys = list(dict.fromkeys([k.strip() for k in keys if k.strip()]))  # dedupe, keep order
        # init structures
        for k in self.keys:
            self.minute_windows.setdefault(k, deque())
            self.daily_counts.setdefault(k, (self._today(), 0))

    def _save_usage_state(self):
        try:
            state = {
                "daily_counts": self.daily_counts,
                "cooldowns": self.cooldowns,
                "exhausted_until": self.exhausted_until,
            }
            json.dump(state, open(self.usage_state_path, "w"))
        except Exception:
            pass

    def _load_usage_state(self):
        if not os.path.exists(self.usage_state_path):
            return
        try:
            state = json.load(open(self.usage_state_path))
            self.daily_counts.update(state.get("daily_counts", {}))
            self.cooldowns.update(state.get("cooldowns", {}))
            self.exhausted_until.update(state.get("exhausted_until", {}))
        except Exception:
            pass

    def _today(self):
        return datetime.utcnow().strftime("%Y-%m-%d")

    def _reset_daily_if_needed(self, key):
        today = self._today()
        day, count = self.daily_counts.get(key, (today, 0))
        if day != today:
            self.daily_counts[key] = (today, 0)
            # clear daily exhaustion
            self.exhausted_until.pop(key, None)

    def _evict_old_minute(self, key, now):
        dq = self.minute_windows.setdefault(key, deque())
        while dq and now - dq[0] >= 60.0:
            dq.popleft()

    async def acquire_key(self, model="gemini-1.5-flash"):
        """
        Returns (key, wait_seconds). If wait_seconds>0, caller should await before using the key.
        Tries to find a key that is not invalid, not in cooldown, not daily-exhausted, and has minute capacity.
        If all keys are temporarily throttled, returns the one with smallest wait_seconds.
        """
        async with self.lock:
            now = time.time()
            best = None  # (wait, key)

            n = len(self.keys)
            for i in range(n):
                idx = (self.ptr + i) % n
                key = self.keys[idx]
                if key in self.invalid:
                    continue

                self._reset_daily_if_needed(key)
                # daily exhaustion check
                if key in self.exhausted_until and now < self.exhausted_until[key]:
                    continue

                # cooldown check
                cd = self.cooldowns.get(key, 0.0)
                if now < cd:
                    wait = max(0.0, cd - now)
                    best = (wait, key) if best is None or wait < best[0] else best
                    continue

                # minute window capacity
                self._evict_old_minute(key, now)
                dq = self.minute_windows[key]
                if len(dq) < self.per_minute:
                    # choose this key immediately
                    self.ptr = (idx + 1) % n
                    return key, 0.0
                else:
                    # compute wait until earliest timestamp ages out
                    wait = max(0.0, 60.0 - (now - dq[0]))
                    best = (wait, key) if best is None or wait < best[0] else best

            # no immediate key; pick the soonest-available one
            if best is None:
                # all keys invalid/exhausted
                raise RuntimeError("No valid Gemini API keys available (all invalid/exhausted).")
            wait, key = best
            # update pointer to this key for next round
            self.ptr = (self.keys.index(key) + 1) % len(self.keys)
            return key, wait

    def record_success(self, key):
        now = time.time()
        # minute window
        self._evict_old_minute(key, now)
        self.minute_windows[key].append(now)
        # daily count
        self._reset_daily_if_needed(key)
        day, count = self.daily_counts.get(key, (self._today(), 0))
        self.daily_counts[key] = (day, count + 1)
        self._save_usage_state()

    def mark_rate_limited(self, key, retry_after_seconds=None, is_daily=False):
        now = time.time()
        if is_daily:
            # exhaust until next UTC midnight
            tomorrow = datetime.utcnow().date() + timedelta(days=1)
            midnight = datetime.combine(tomorrow, datetime.min.time())
            self.exhausted_until[key] = midnight.timestamp()
        else:
            backoff = retry_after_seconds if retry_after_seconds is not None else 15.0
            # add a bit of jitter
            self.cooldowns[key] = now + float(backoff) + (0.25 * (1 + (now % 1)))
        self._save_usage_state()

    def mark_invalid(self, key):
        self.invalid.add(key)
        self._save_usage_state()
