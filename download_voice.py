import os
import urllib.request

def download_piper_model():
    models_dir = os.path.join(os.path.dirname(__file__), "models")
    os.makedirs(models_dir, exist_ok=True)
    
    model_name = "en_US-lessac-low.onnx"
    json_name = "en_US-lessac-low.onnx.json"
    
    onnx_url = "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/low/en_US-lessac-low.onnx"
    json_url = "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/low/en_US-lessac-low.onnx.json"
    
    onnx_path = os.path.join(models_dir, model_name)
    json_path = os.path.join(models_dir, json_name)
    
    if not os.path.exists(onnx_path):
        print(f"Downloading {model_name}...")
        urllib.request.urlretrieve(onnx_url, onnx_path)
        
    if not os.path.exists(json_path):
        print(f"Downloading {json_name}...")
        urllib.request.urlretrieve(json_url, json_path)
        
    print("Download complete.")
    
if __name__ == "__main__":
    download_piper_model()
