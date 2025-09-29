import numpy as np
import cv2


def analyze_results(results,threshold=0.0):
    faces=[]
    for det in results:
        conf = det[-1]
        if conf>threshold:
            face={}
            bbox = det[0:4].astype(np.int32)
            face["bbox"]=[bbox[0], bbox[1], bbox[0]+bbox[2], bbox[1]+bbox[3]]
            face["confidence"]=conf
            landmarks = det[4:14].astype(np.int32).reshape((5,2))
            face["landmarks"]={}
            face["landmarks"]["right_eye"]=tuple(landmarks[0])
            face["landmarks"]["left_eye"]=tuple(landmarks[1])
            face["landmarks"]["nose_tip"]=tuple(landmarks[2])
            face["landmarks"]["right_mouth_corner"]=tuple(landmarks[3])
            face["landmarks"]["left_mouth_corner"]=tuple(landmarks[4])
            faces.append(face)
    return faces

def hex_to_bgr(hex_code):
    hex_code = hex_code.lstrip('#')
    return tuple(int(hex_code[i:i+2], 16) for i in (4, 2, 0))


def visualize(image, faces,bounding_box=True,keypoints=False,display_prediction_labels=True,square_blur_face=False):
    for face in faces:
        bbox = face["bbox"]
        x1, y1, x2, y2 = bbox
        if square_blur_face:
            try:
                pixel_size = 0.1
                x1, y1, x2, y2 = bbox

                if x1 >= x2 or y1 >= y2:
                    print("Invalid bounding box coordinates:", bbox)
                    continue

                face_img = image[y1:y2, x1:x2].copy()
                
                desired_width = x2 - x1
                desired_height = y2 - y1
                
                small_width = int(desired_width * pixel_size)
                small_height = int(desired_height * pixel_size)

                small_width = max(1, small_width)
                small_height = max(1, small_height)

                face_img = cv2.resize(
                    face_img,
                    dsize=(small_width, small_height),
                    interpolation=cv2.INTER_NEAREST,
                )
                
                face_img_resized = cv2.resize(
                    face_img,
                    dsize=(desired_width, desired_height),
                    interpolation=cv2.INTER_NEAREST,
                )
                
                if face_img_resized.shape[0] != (y2 - y1) or face_img_resized.shape[1] != (x2 - x1):
                    blank_face_img = np.zeros((desired_height, desired_width, 3), dtype=np.uint8)

                    actual_height, actual_width = face_img_resized.shape[:2]

                    if actual_height > desired_height or actual_width > desired_width:
                        face_img_resized = cv2.resize(face_img_resized, (desired_width, desired_height), interpolation=cv2.INTER_LINEAR)

                    blank_face_img[:actual_height, :actual_width] = face_img_resized

                    face_img_resized = blank_face_img

                image[y1:y2, x1:x2] = face_img_resized
            except Exception as e:
                pass
        if bounding_box:
            color = hex_to_bgr("#00ff51")

            cv2.rectangle(image, (x1, y1), (x2, y2), color, 1)
#         if keypoints:
#             # Draw landmarks with distinct colors
#             landmarks = face["landmarks"]
#             right_eye = landmarks["right_eye"]
#             left_eye = landmarks["left_eye"]
#             nose_tip = landmarks["nose_tip"]
#             right_mouth_corner = landmarks["right_mouth_corner"]
#             left_mouth_corner = landmarks["left_mouth_corner"]
#             cv2.circle(image, right_eye, 2, hex_to_bgr("#ffffff"), 2)
#             cv2.circle(image, left_eye, 2, hex_to_bgr("#ff0000"), 2)
#             cv2.circle(image, nose_tip, 2, hex_to_bgr("#00ffd8"), 2)
#             cv2.circle(image, right_mouth_corner, 2, hex_to_bgr("#ff00ff"), 2)
#             cv2.circle(image, left_mouth_corner, 2, hex_to_bgr("#ffd500"), 2)
                    # confidence = round(face["confidence"], 2)
        # cv.putText(image, str(confidence), (x1, y1 -10), cv.FONT_HERSHEY_DUPLEX, 0.5, (0, 0, 255))

        if display_prediction_labels:
            margin = 5
            thickness = 1
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.8
            text = '{:.2f}'.format(face["confidence"])
            text_size = cv2.getTextSize(text, font, font_scale, thickness)[0]
            text_x = bbox[0]
            text_y = bbox[1] - text_size[1] - margin
            cv2.rectangle(image, (text_x, text_y), (text_x + text_size[0], text_y + text_size[1]), hex_to_bgr("#006aff"), -1)

            cv2.putText(image, text, (text_x, text_y + text_size[1]), font, font_scale, (255,255,255), thickness)
    return image
