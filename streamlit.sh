#!/bin/bash
# Start aplikacji na Azure App Service (Linux, Python).
# Komenda startowa w portalu: bash /home/site/wwwroot/streamlit.sh
cd /home/site/wwwroot
python -m pip install -r requirements.txt
python -m streamlit run app.py --server.port 8000 --server.address 0.0.0.0
