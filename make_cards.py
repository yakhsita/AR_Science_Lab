import cv2
import numpy as np

aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)

cards = {
    0: "card_0_water.png",
    1: "card_1_earth.png",
    2: "card_2_atom.png"
}

for marker_id, filename in cards.items():
    marker = cv2.aruco.generateImageMarker(aruco_dict, marker_id, 400)
    # Add a white border so the webcam spots the black square easily
    card = np.ones((480, 480), dtype=np.uint8) * 255
    card[40:440, 40:440] = marker
    cv2.imwrite(filename, card)
    print(f"Created {filename}")