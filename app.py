import cv2
import numpy as np
import networkx as nx

# ---- Step 1: Load image ----
img = cv2.imread('img/pmi.jpg')  # <-- adjust path if needed
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

# ---- Step 2: Detect yellow/orange points ----
yellow_lower = np.array([20, 100, 100])
yellow_upper = np.array([30, 255, 255])
orange_lower = np.array([10, 100, 100])
orange_upper = np.array([20, 255, 255])

yellow_mask = cv2.inRange(hsv, yellow_lower, yellow_upper)
orange_mask = cv2.inRange(hsv, orange_lower, orange_upper)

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

yellow_points = get_centers(yellow_mask)
orange_points = get_centers(orange_mask)
print("Yellow points detected:", yellow_points)
print("Orange points detected:", orange_points)

# ---- Step 3: Detect black and blue paths ----
black_lower = np.array([0,0,0])
black_upper = np.array([180,255,50])
black_mask = cv2.inRange(hsv, black_lower, black_upper)

blue_lower = np.array([100,150,0])
blue_upper = np.array([140,255,255])
blue_mask = cv2.inRange(hsv, blue_lower, blue_upper)

path_mask = cv2.bitwise_or(black_mask, blue_mask)

# Optional dilation to close small gaps
kernel = np.ones((3,3), np.uint8)
binary = cv2.dilate(path_mask, kernel, iterations=1)

# ---- Step 4: Snap points to nearest path ----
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

yellow1 = snap_to_path(yellow_points[0], binary)
yellow2 = snap_to_path(yellow_points[1], binary)
orange1 = snap_to_path(orange_points[0], binary)
orange2 = snap_to_path(orange_points[1], binary)

print("Snapped yellow points:", yellow1, yellow2)
print("Snapped orange points:", orange1, orange2)

# ---- Step 5: Build graph ----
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

# ---- Step 6: Safe shortest path ----
def safe_shortest_path(G, p1, p2):
    if p1 in G and p2 in G and nx.has_path(G, p1, p2):
        path = nx.shortest_path(G, p1, p2, weight='weight')
        length = nx.shortest_path_length(G, p1, p2, weight='weight')
        return path, length
    else:
        return None, None

shortest_yellow, len_yellow = safe_shortest_path(G, yellow1, yellow2)
shortest_orange, len_orange = safe_shortest_path(G, orange1, orange2)

# ---- Step 7: Practical longest path (fast method) ----
longest_path, len_longest = None, None
if yellow1 in G and orange2 in G and nx.has_path(G, yellow1, orange2):
    longest_path = nx.shortest_path(G, yellow1, orange2, weight='weight')
    len_longest = nx.shortest_path_length(G, yellow1, orange2, weight='weight')

# ---- Step 8: Print results ----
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

# ---- Step 9: Visualize with thicker lines ----
img_result = img.copy()

def draw_path(image, path, color, thickness=3):
    for i in range(len(path)-1):
        pt1 = (path[i][0], path[i][1])
        pt2 = (path[i+1][0], path[i+1][1])
        cv2.line(image, pt1, pt2, color, thickness)

if shortest_yellow:
    draw_path(img_result, shortest_yellow, (0,255,0), thickness=4)   # Green

if shortest_orange:
    draw_path(img_result, shortest_orange, (255,0,0), thickness=4)   # Blue

if longest_path:
    draw_path(img_result, longest_path, (0,0,255), thickness=4)      # Red

cv2.imwrite("mapped_result_clear.png", img_result)
print("Clear result image saved as mapped_result_clear.png")
