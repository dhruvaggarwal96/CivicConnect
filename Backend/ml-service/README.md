# Road-condition model service

This service calls a private Roboflow model for `pothole`, `garbage`, `flooding`, `road_blockage`, and `accident` detection. The Roboflow key stays here, never in either Expo app or the dashboard.

```powershell
cd 'C:\Users\LENOVO\Desktop\SIH Project\Backend\ml-service'
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
uvicorn main:app --host 0.0.0.0 --port 8001
```

Set `ROBOFLOW_API_KEY` and either `ROBOFLOW_MODEL_ID` or `ROBOFLOW_INFERENCE_URL` in `.env`. For a newer RF-DETR model, copy its full Serverless Hosted API model URL from Roboflow **Code Samples** into `ROBOFLOW_INFERENCE_URL`. The Node backend calls this service at `http://127.0.0.1:8001` by default.

Set `ROBOFLOW_API_KEY` and a model endpoint before running detection. Demo fallback is disabled so uploads always use the real configured model.
