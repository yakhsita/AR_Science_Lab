<div align="center">

# 🔬 AR Science Lab

### Hold a paper card up to your webcam and a 3D model of a planet, an atom or a molecule appears on it.

![AR Science Lab: water molecule, Earth & Moon, carbon atom](docs/screenshots/banner.png)

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-ArUco-5C3EE8?logo=opencv&logoColor=white)
![OpenGL](https://img.shields.io/badge/OpenGL-GLSL%20shaders-5586A4?logo=opengl&logoColor=white)
![pygame-ce](https://img.shields.io/badge/pygame--ce-window%20%26%20fonts-2E8B57)
![No assets needed](https://img.shields.io/badge/3D%20assets-100%25%20procedural-ff9f1c)

</div>

---

## ✨ What is it?

**AR Science Lab** is a small augmented-reality app for learning science. You print three marker cards and show one to your webcam. The app tracks the card and places a 3D model on it, and the model moves with the card when you tilt or turn it.

No 3D model files or image downloads are needed. The code generates everything when it runs, including the planet surfaces and the Moon's craters.

<div align="center">

![All three models](docs/screenshots/hero.png)

</div>

---

## 🧪 The models

<table>
<tr>
<td width="33%" align="center"><img src="docs/screenshots/water.png" alt="Water molecule"/><br/><b>Card 0 · Water (H₂O)</b></td>
<td width="33%" align="center"><img src="docs/screenshots/earth.png" alt="Earth and Moon"/><br/><b>Card 1 · Earth & Moon</b></td>
<td width="33%" align="center"><img src="docs/screenshots/atom.png" alt="Carbon atom"/><br/><b>Card 2 · Carbon atom</b></td>
</tr>
<tr>
<td valign="top">

- Glossy red oxygen and white hydrogen atoms
- Correct **104.5°** bond angle
- The bonds gently **stretch and bend**, the way real molecules vibrate
- Red glow around oxygen (slightly **negative**) and blue glow around hydrogen (slightly **positive**), showing why water is *polar*

</td>
<td valign="top">

- Oceans, deserts, forests, mountains and ice caps
- Drifting clouds, sunlight glinting off the oceans and a glowing blue **atmosphere**
- **City lights** on the night side
- Earth's axis tilted **23.4°**
- A cratered **Moon** that always shows Earth the same face

</td>
<td valign="top">

- A nucleus of **6 protons** (red) and **6 neutrons** (silver) that jiggles slightly
- **6 electrons** on three tilted orbits
- Electrons glow and leave **light trails** along their orbits
- Warm glow from the nucleus

</td>
</tr>
</table>

Each model sits on a glowing platform that covers the printed marker. Models **pop in** when a card is spotted and **shrink away** when it's removed.

---

## 🚀 Quick start

```powershell
# 1. Set up (Windows PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt

# 2. Make the marker cards, then print them
python make_cards.py

# 3. Launch the lab
python ar_science_lab.py
```

> ⏳ **First launch takes about 40 seconds.** The app is creating the Earth, cloud and Moon images. It saves them in `assets/`, so later launches start instantly.

### 🃏 The cards

| Card 0 · Water | Card 1 · Earth | Card 2 · Atom |
|:---:|:---:|:---:|
| <img src="card_0_water.png" width="140"/> | <img src="card_1_earth.png" width="140"/> | <img src="card_2_atom.png" width="140"/> |

Print them so the **black square is about 5 cm wide**. That makes the models the right size. Keep the whole card in view and avoid glare on the paper.

### 🖥️ No webcam? No printer? Try demo mode

```powershell
python ar_science_lab.py --demo          # all three models on virtual cards
python ar_science_lab.py --demo --only 1 # close-up of Earth & Moon
```

If no webcam is found, the app switches to demo mode by itself.

### ⌨️ Controls & options

| Key / flag | What it does |
|---|---|
| `Esc` or close window | Quit |
| `--demo` | Use virtual cards instead of the webcam |
| `--only N` | Demo close-up of one model (`0`, `1` or `2`) |
| `--screenshot FILE` | Save a frame and exit (used to make the pictures in this README) |
| `--shot-at SECONDS` | When to take that screenshot (default `3`) |

---

## ⚙️ How it works

```mermaid
flowchart LR
    A[📷 Webcam frame] --> B[OpenCV<br/>ArUco detection]
    B --> C[solvePnP<br/>card position + angle]
    C --> D[Smoothing<br/>no jitter]
    D --> E[OpenGL camera<br/>matched to the lens]
    E --> F[GLSL shaders<br/>light, shine, glow]
    F --> G[✨ Model on the card]
    A --> H[Video background] --> G
```

1. **Finding the card.** OpenCV spots the black-and-white ArUco pattern and works out the card's position and angle in 3D.
2. **Keeping it steady.** The position is smoothed between frames so the models don't wobble. If the card is hidden for a moment, the model stays put instead of flickering.
3. **Matching the camera.** The 3D camera copies the webcam's field of view, so models look attached to the card.
4. **Drawing it.** Small graphics programs (shaders) light each surface. They add the shine on the atoms, the bumps on the mountains and craters, the city lights, and the blue glow at Earth's edge.
5. **Generating textures.** Layered random patterns are drawn on a sphere to make continents, clouds and Moon craters, so the textures have no seams.

---

## 📁 Project layout

```
AR_Science_Lab/
├── ar_science_lab.py     # the whole app: tracking, shaders, models, labels
├── PROJECT_NOTES.md      # in-depth explanation + viva prep (CGIP)
├── make_cards.py         # makes the printable marker cards
├── card_*.png            # ready-to-print marker cards
├── assets/               # planet images, created on first run
├── docs/screenshots/     # pictures used in this README
└── requirements.txt
```

---

## 🛠️ Troubleshooting

| Problem | Try this |
|---|---|
| Model doesn't appear | Make the room brighter, keep the whole card in view, and don't cover its white border |
| Model shakes | Hold the card still, or print it larger |
| Black or empty window | Update your graphics driver (the app needs OpenGL 2.1 or newer) |
| Wrong camera opens | Change `cv2.VideoCapture(0)` to `1` in `ar_science_lab.py` |
| Planets look strange | Delete the `assets/` folder so the images are made again |

---

## 💡 Ideas for next experiments

- 🌋 More cards: DNA double helix, the Solar System, a methane (CH₄) molecule
- 🖐️ Touch interaction: tap a model to show fun facts
- 🔊 Sound effects when a model appears
- 📱 A phone version using the same markers

<div align="center">

**Made for curious minds. Point, look, and explore.** 🌍⚛️💧

</div>
