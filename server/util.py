import joblib
import json
import numpy as np
import base64
import cv2
from wavelet import w2d

celeb_number = {}
celeb_name = {}

model = None


def classify_image(base64_img, img_path=None):
    images = get_cropped_img(img_path, base64_img)

    result = []
    for img in images:
        scaled_img = cv2.resize(img, (32, 32))
        transformed_img = w2d(img, 'db1', 5)
        scaled_transform_img = cv2.resize(transformed_img, (32, 32))
        combined_img = np.vstack((scaled_img.reshape(32 * 32 * 3, 1), scaled_transform_img.reshape(32 * 32, 1)))

        len_image_array = 32 * 32 * 3 + 32 * 32

        final = combined_img.reshape(1, len_image_array).astype(float)
        result.append({
            'class': celeb_no_to_name(model.predict(final)[0]),
            'class_probability': np.around(model.predict_proba(final) * 100, 2).tolist()[0],
            'class_dictionary': celeb_number
        })

    return result


def celeb_no_to_name(celeb_no):
    return celeb_name[celeb_no]


def load_saved_artifacts():
    print("loading saved artifacts...start")
    global celeb_number
    global celeb_name

    with open("./artifacts/celeb_no.json", "r") as f:
        celeb_number = json.load(f)
        celeb_name = {value: key for key, value in celeb_number.items()}

    global model
    if model is None:
        with open('./artifacts/Project2.pkl', 'rb') as f:
            model = joblib.load(f)
    print("loading saved artifacts...done")


def img_from_base64(base64_string):
    base64_img_part = base64_string.split(',')[1]
    img_data = np.frombuffer(base64.b64decode(base64_img_part), np.uint8)
    real_img = cv2.imdecode(img_data, cv2.IMREAD_COLOR)
    return real_img


def get_cropped_img(image_path, base64_image):
    face_cascade = cv2.CascadeClassifier('./opencv/haarcascades/haarcascade_frontalface_default.xml')
    eye_cascade = cv2.CascadeClassifier('./opencv/haarcascades/haarcascade_eye.xml')

    if image_path:
        img = cv2.imread(image_path)
    else:
        img = img_from_base64(base64_image)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    cropped_faces = []
    for (x, y, w, h) in faces:
        roi_gray = gray[y:y + h, x:x + w]
        roi_color = img[y:y + h, x:x + w]
        eyes = eye_cascade.detectMultiScale(roi_gray)
        if len(eyes) >= 2:
            cropped_faces.append(roi_color)
    return cropped_faces


def base64_img_virat():
    with open("b64.txt") as f:
        return f.read()


if __name__ == '__main__':
    load_saved_artifacts()

    print(classify_image(base64_img_virat(), None))

    # print(classify_image(None, "./test_images/federer1.jpg"))
    # print(classify_image(None, "./test_images/federer2.jpg"))

