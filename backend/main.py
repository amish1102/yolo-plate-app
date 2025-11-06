from fastapi import FastAPI, File, UploadFile, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
import shutil
import os
from yolo_model import detect_license_plates

app = FastAPI(title="License Plate Detection API", description="YOLO + LPRNet", version="1.0")

# Directory setup
UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

# Serve uploads folder as static files
app.mount("/uploads", StaticFiles(directory=UPLOAD_DIR), name="uploads")

# Root UI page
@app.get("/", response_class=HTMLResponse)
async def home():
    return """
    <html>
        <head>
            <title>License Plate Detection</title>
            <style>
                body { font-family: Arial, sans-serif; text-align: center; background: #f4f4f9; margin-top: 50px; }
                h1 { color: #333; }
                form { margin: 20px auto; padding: 20px; background: white; border-radius: 10px; width: 400px; box-shadow: 0 4px 10px rgba(0,0,0,0.1); }
                input[type="file"] { padding: 10px; border: 1px solid #ccc; border-radius: 5px; width: 90%; }
                button { margin-top: 15px; padding: 10px 20px; border: none; background: #007BFF; color: white; border-radius: 5px; cursor: pointer; }
                button:hover { background: #0056b3; }
                img { margin-top: 20px; max-width: 80%; border-radius: 10px; border: 2px solid #ddd; }
                .loading { color: #555; font-style: italic; margin-top: 15px; }
            </style>
        </head>
        <body>
            <h1>🚗 License Plate Detection</h1>
            <form id="uploadForm" enctype="multipart/form-data">
                <input type="file" name="file" accept="image/*" required><br>
                <button type="submit">Detect Plate</button>
                <p id="status" class="loading"></p>
            </form>
            <div id="result"></div>

            <script>
                const form = document.getElementById('uploadForm');
                const resultDiv = document.getElementById('result');
                const statusText = document.getElementById('status');

                form.addEventListener('submit', async (e) => {
                    e.preventDefault();
                    statusText.innerText = "🔍 Detecting license plate, please wait...";
                    resultDiv.innerHTML = "";

                    const formData = new FormData(form);
                    const response = await fetch('/detect/', {
                        method: 'POST',
                        body: formData
                    });

                    const data = await response.json();
                    statusText.innerText = "";

                    if (data.status === "success") {
                        resultDiv.innerHTML = `
                            <h3>✅ ${data.plate_count} Plate(s) Detected</h3>
                            <p><b>Detected Text:</b> ${data.detected_plates.join(", ")}</p>
                            <img src="${data.annotated_image}" alt="Detected Image">
                        `;
                    } else {
                        resultDiv.innerHTML = `<p>❌ No license plate detected.</p>`;
                    }
                });
            </script>
        </body>
    </html>
    """


@app.post("/detect/")
async def detect(file: UploadFile = File(...)):
    temp_path = os.path.join(UPLOAD_DIR, file.filename)
    with open(temp_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    # Run YOLO + OCR
    output_path, plate_count, recognized_texts = detect_license_plates(temp_path)

    if plate_count == 0:
        return JSONResponse({
            "status": "no_plate_detected",
            "message": "No license plates found in the image."
        })

    # Return the URL to the annotated image
    return JSONResponse({
        "status": "success",
        "detected_plates": recognized_texts,
        "plate_count": plate_count,
        "annotated_image": f"/uploads/{os.path.basename(output_path)}"
    })
