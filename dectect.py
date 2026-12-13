from ultralytics import YOLO


def dectec_img(
        src: str = "https://ultralytics.com/images/bus.jpg",
        output_path: str ="result.jpg"
) ->  None:

    model = YOLO("yolov8n.pt")

    results = model.predict(source=src)

    results[0].save(filename=output_path)
    print(f"Dectection complete. Saved annotated image to {output_path}")

def dectect_webcam() -> None:
    model = YOLO("yolov8n.pt")
    model.predict(source=0, show=True)

if __name__ == "__main__":
    dectec_img()
    # dectect_webcam() 

