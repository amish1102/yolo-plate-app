const uploadBtn = document.getElementById("uploadBtn");
const imageInput = document.getElementById("imageUpload");
const outputImage = document.getElementById("outputImage");
const plateCount = document.getElementById("plateCount");

uploadBtn.addEventListener("click", async () => {
  const file = imageInput.files[0];
  if (!file) {
    alert("Please select an image first!");
    return;
  }

  const formData = new FormData();
  formData.append("file", file);

  plateCount.innerText = "Detecting...";
  outputImage.src = "";

  const response = await fetch("http://127.0.0.1:8000/detect/", {
    method: "POST",
    body: formData,
  });

  if (!response.ok) {
    alert("Error during detection");
    return;
  }

  // response contains the annotated image and count
  const blob = await response.blob();
  const count = response.headers.get("X-License-Count");
  const imageUrl = URL.createObjectURL(blob);

  outputImage.src = imageUrl;
  plateCount.innerText = `License Plates Detected: ${count}`;
});
