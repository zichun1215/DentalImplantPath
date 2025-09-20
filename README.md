# 🦷 Dental Implant Path Planning

This project detects dental implants and missing tooth gaps from periapical X-ray images using **YOLOv8**.  
By fitting ellipses to segmentation masks, the algorithm extracts minor axes and computes the angular bisector between adjacent teeth to generate the **optimal implant path**.  
The resulting path is drawn as a **blue line** over the original image.

---

## 📌 Features
- YOLOv8-based detection and segmentation
- Automatic ellipse fitting on tooth masks
- Gap detection with adjustable thresholds
- Best implant path calculation using angular bisector
- Output visualization with blue implant path on original images

---

## 🛠 Installation
Install dependencies:
```bash
pip install -r requirements.txt
