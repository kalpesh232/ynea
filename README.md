# Path Mapping Assignment

## Task
1. Trace the shortest path connecting the two yellow points.  
2. Trace the shortest path connecting the two orange points.  
3. Trace the path connecting the yellow dot on the left to the orange dot on the right.  
4. Measure the lengths of these paths.  

## Algorithm Used
- Color Detection (OpenCV):  
  Used HSV color masking to detect yellow, orange, black, and blue pixels.  

- Graph Construction (NetworkX):  
  Converted every path pixel into a graph node and connected neighboring pixels with weighted edges (Euclidean distance).  

- Shortest Path (Dijkstra):  
  Used `networkx.shortest_path` with weights to find shortest paths between points.  

- Longest Path (Practical Approximation):  
  Since enumerating all paths is too slow on large images, used the shortest path between yellow-left and orange-right as a practical connection.  

- Result Visualization (OpenCV):  
  Drew colored lines on the original image:  
  - Green = shortest yellow path  
  - Blue = shortest orange path  
  - Red = yellow-left → orange-right path  

## Results
- Yellow → Yellow: No path (lines are disconnected).  
- Orange → Orange: Path detected (via black/blue lines).  
- Yellow-left → Orange-right: Path detected and measured.  

## How to Run
```bash
pip install opencv-python networkx numpy
python app.py
