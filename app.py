import cv2
import numpy as np
import networkx as nx

# * **cv2**: OpenCV for image processing.
# * **numpy (np)**: fast array/matrix math.
# * **networkx (nx)**: graph algorithms (shortest path, etc.).


# Step 1 — Load & convert image

img = cv2.imread('img/pmi.jpg')  # <-- adjust path if needed
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

# * `cv2.imread(...)` reads your input image from the `img/` folder.
# * OpenCV reads in **BGR** format by default; you convert to **HSV** because color masking is much easier in HSV.


# Step 2 — Detect yellow/orange points

yellow_lower = np.array([20, 100, 100])
yellow_upper = np.array([30, 255, 255])
orange_lower = np.array([10, 100, 100])
orange_upper = np.array([20, 255, 255])

# * These are your **HSV ranges** for yellow and orange.
#   * Each is `[H, S, V]` lower/upper threshold.

yellow_mask = cv2.inRange(hsv, yellow_lower, yellow_upper)
orange_mask = cv2.inRange(hsv, orange_lower, orange_upper)

# * `inRange` makes **binary masks** where pixels in the range are 255 (white) and others are 0 (black).

def get_centers(mask):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    centers = []
    for cnt in contours:
        M = cv2.moments(cnt)
        if M['m00'] != 0:
            cx = int(M['m10']/M['m00'])
            cy = int(M['m01']/M['m00'])
            centers.append((cx, cy))
    return centers

# * **findContours**: finds blobs in the mask.
# * **Moments**: compute the centroid `(cx, cy)` of each blob (your dot center).

yellow_points = get_centers(yellow_mask)
orange_points = get_centers(orange_mask)
print("Yellow points detected:", yellow_points)
print("Orange points detected:", orange_points)


# * Detects and prints all yellow/orange point coordinates found.


# Step 3 — Detect black and blue path pixels

black_lower = np.array([0,0,0])
black_upper = np.array([180,255,50])
black_mask = cv2.inRange(hsv, black_lower, black_upper)

blue_lower = np.array([100,150,0])
blue_upper = np.array([140,255,255])
blue_mask = cv2.inRange(hsv, blue_lower, blue_upper)

# * Two color ranges: **black** (very low V) and **blue** (your zig-zag line).

path_mask = cv2.bitwise_or(black_mask, blue_mask)


# * Combines both masks → **all path pixels** are 255.

kernel = np.ones((3,3), np.uint8)
binary = cv2.dilate(path_mask, kernel, iterations=1)


# * **Dilate** expands white pixels a bit to **close tiny gaps** so paths don’t break.

# Step 4 — Snap the detected points onto the path

def snap_to_path(point, binary, search=10):
    x0, y0 = point
    min_dist = 1e9
    nearest = None
    for y in range(max(0, y0-search), min(binary.shape[0], y0+search)):
        for x in range(max(0, x0-search), min(binary.shape[1], x0+search)):
            if binary[y, x] == 255:
                d = (x-x0)**2 + (y-y0)**2
                if d < min_dist:
                    min_dist = d
                    nearest = (x, y)
    return nearest

# * Sometimes your dot center isn’t exactly on a path pixel.
# * This function searches a **square window (±search px)** around the dot and picks the **closest white pixel** (path).

yellow1 = snap_to_path(yellow_points[0], binary)
yellow2 = snap_to_path(yellow_points[1], binary)
orange1 = snap_to_path(orange_points[0], binary)
orange2 = snap_to_path(orange_points[1], binary)

print("Snapped yellow points:", yellow1, yellow2)
print("Snapped orange points:", orange1, orange2)

# * Snaps both yellow/orange endpoints onto the path and prints the new coordinates.

# Step 5 — Build a pixel graph for the path

G = nx.Graph()
rows, cols = binary.shape
for y in range(rows):
    for x in range(cols):
        if binary[y, x] == 255:
            G.add_node((x, y))
            for dx in [-1, 0, 1]:
                for dy in [-1, 0, 1]:
                    if dx == 0 and dy == 0:
                        continue
                    nx_, ny_ = x+dx, y+dy
                    if 0 <= nx_ < cols and 0 <= ny_ < rows:
                        if binary[ny_, nx_] == 255:
                            G.add_edge((x, y), (nx_, ny_), weight=np.hypot(dx, dy))

# * Iterates over every pixel; if it’s a path pixel (255), it becomes a **node**.
# * Connects to its **8 neighbors** if they’re also path pixels.
# * **Edge weight** is `hypot(dx,dy)` → 1 for straight neighbors, √2 for diagonals (true Euclidean step).



# Step 6 — Safe shortest path helper

def safe_shortest_path(G, p1, p2):
    if p1 in G and p2 in G and nx.has_path(G, p1, p2):
        path = nx.shortest_path(G, p1, p2, weight='weight')
        length = nx.shortest_path_length(G, p1, p2, weight='weight')
        return path, length
    else:
        return None, None

# * Checks that both endpoints are valid graph nodes and **connected**.
# * Uses **Dijkstra** internally (because you passed `weight`) to get the **shortest path** and its **length**.
# * Returns `(None, None)` if no path exists (so your script doesn’t crash).


shortest_yellow, len_yellow = safe_shortest_path(G, yellow1, yellow2)
shortest_orange, len_orange = safe_shortest_path(G, orange1, orange2)


# * Computes the two shortest paths you need (yellow↔yellow, orange↔orange).


# Step 7 — “Longest path” (practical version)

longest_path, len_longest = None, None
if yellow1 in G and orange2 in G and nx.has_path(G, yellow1, orange2):
    longest_path = nx.shortest_path(G, yellow1, orange2, weight='weight')
    len_longest = nx.shortest_path_length(G, yellow1, orange2, weight='weight')

# * True **longest simple path** on a pixel graph is intractable (combinatorial explosion).
# * So you use a **practical connection**: just compute **a path** (the shortest) between yellow-left and orange-right.
# * This runs fast and meets the assignment’s “connect these two” requirement.


# Step 8 — Report results

if shortest_yellow:
    print("Shortest yellow path length:", len_yellow)
else:
    print("No path between yellow points.")

if shortest_orange:
    print("Shortest orange path length:", len_orange)
else:
    print("No path between orange points.")

if longest_path:
    print("Yellow-left → Orange-right path length:", len_longest)
else:
    print("No connected path from yellow-left to orange-right.")

# * Prints lengths if paths exist; otherwise prints a clear “No path” message.
# * **Units** are in **pixels** unless you convert using a known scale.


# Step 9 — Draw thicker, clear lines & save

img_result = img.copy()

def draw_path(image, path, color, thickness=3):
    for i in range(len(path)-1):
        pt1 = (path[i][0], path[i][1])
        pt2 = (path[i+1][0], path[i+1][1])
        cv2.line(image, pt1, pt2, color, thickness)

# * Helper that draws the path as **smooth connected line segments** with chosen thickness (much clearer than recoloring individual pixels).


if shortest_yellow:
    draw_path(img_result, shortest_yellow, (0,255,0), thickness=4)   # Green

if shortest_orange:
    draw_path(img_result, shortest_orange, (255,0,0), thickness=4)   # Blue

if longest_path:
    draw_path(img_result, longest_path, (0,0,255), thickness=4)      # Red


# * Draws green, blue, red paths (thickness 4 px) so they’re **clearly visible**.

cv2.imwrite("mapped_result_clear.png", img_result)
print("Clear result image saved as mapped_result_clear.png")

# * Saves the final, clear visualization.