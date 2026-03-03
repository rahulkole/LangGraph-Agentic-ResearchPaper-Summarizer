import requests
requests.post("http://localhost:8000/summarize", json={
    "arxiv_url": "https://arxiv.org/abs/2301.00001",
    "email": "your_email_id@email..com" 
})