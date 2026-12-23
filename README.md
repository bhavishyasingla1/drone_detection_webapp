# Drone Detection Web App

**Point your webcam at a drone and see it marked in the browser.** A small Flask server runs a trained YOLOv8 model on each camera frame and sends back the picture with a box around the drone.

![The web app with the camera view and the start and stop buttons](docs/screenshots/home.jpg)

**About the [online demo](https://drone-detection-webapp.onrender.com):** it shows the screen only. Detection does not work there at the moment. Run it on your computer to see it work.

## Run it

You need Python 3.10 or newer.

```bash
git clone https://github.com/bhavishyasingla1/drone_detection_webapp.git
cd drone_detection_webapp
pip install -r requirements.txt
python app.py
```

Open `http://127.0.0.1:10000`, allow the camera and press **Start Detection**.

## How it works

1. The page takes a frame from your webcam and sends it to `/process_frame`.
2. `app.py` makes the frame smaller, runs the model and draws a green box with a score.
3. The page shows the returned picture.

| File | What it does |
|---|---|
| `app.py` | Flask server and detection code |
| `templates/index.html` | The page with the camera view |
| `yolov8n_trained.pt` | The trained model |

The model comes from my [drone detection project](https://github.com/bhavishyasingla1/drone_detection), which also works on video files.

## License

[MIT](LICENSE)

---

Made by [Bhavishya Singla](https://bhavishyasingla.com). I build things with AI and show you how. [GitHub](https://github.com/bhavishyasingla1) · [LinkedIn](https://www.linkedin.com/in/bhavishyasingla1/)
