#!/bin/bash

sudo apt update
sudo apt install -y nmap sqlmap gobuster nikto metasploit-framework subfinder ffuf nuclei zap-cli python3 python3-pip
pip install -r requirements.txt
playwright install

cat <<EOF > config.yaml
# (sample as above)
EOF

# Validate Collections.json (assume user provides it)
python -m json.tool Collections.json > /dev/null || echo "Fix Collections.json errors!"

export GEMINI_API_KEY=your_key

python ai_api_pentester.py --testingType blackbox --scope Collections
