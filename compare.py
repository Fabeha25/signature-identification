import cv2
import numpy as np

# ==========================
# Step 1: Load Images
# ==========================

img1 = cv2.imread("signature1.png")
img2 = cv2.imread("signature2.png")

# Check if images are loaded successfully
if img1 is None:
    print("Error: signature1.png not found!")
    exit()

if img2 is None:
    print("Error: signature2.png not found!")
    exit()

print("Images loaded successfully!")

# ==========================
# Step 2: Resize Images
# ==========================

img1 = cv2.resize(img1, (300, 150))
img2 = cv2.resize(img2, (300, 150))

# ==========================
# Step 3: Convert to Grayscale
# ==========================

gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

# ==========================
# Step 4: Find Difference
# ==========================

difference = cv2.absdiff(gray1, gray2)

# ==========================
# Step 5: Calculate Difference Score
# ==========================

score = np.sum(difference) / difference.size

print("\nDifference Score:", round(score, 2))

# ==========================
# Step 6: Check Match
# ==========================

threshold = 25

if score < threshold:
    print("✅ Signatures Match")
else:
    print("❌ Signatures Do Not Match")

# ==========================
# Step 7: Display Images
# ==========================

cv2.imshow("Signature 1", img1)
cv2.imshow("Signature 2", img2)
cv2.imshow("Difference", difference)

cv2.waitKey(0)
cv2.destroyAllWindows()