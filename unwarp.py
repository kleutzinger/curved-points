import cv2
import yaml
import numpy as np

# Load YAML data
def load_yaml_file(filepath):
    with open(filepath, 'r') as file:
        return yaml.load(file, Loader=yaml.FullLoader)

y = load_yaml_file('output.yaml')
# Load bounding box points
top = y['top']
bottom = y['bottom']
left = y['left']
right = y['right']

# Convert to NumPy arrays for easier manipulation
top = np.array(top, dtype='float32')
bottom = np.array(bottom, dtype='float32')
left = np.array(left, dtype='float32')
right = np.array(right, dtype='float32')

# Define the target rectangle (1.21 aspect ratio)
rect_width = 1210
rect_height = 1000
target_top = np.linspace([0, 0], [rect_width, 0], len(top))
target_bottom = np.linspace([0, rect_height], [rect_width, rect_height], len(bottom))
target_left = np.linspace([0, 0], [0, rect_height], len(left))
target_right = np.linspace([rect_width, 0], [rect_width, rect_height], len(right))

# Create dense grid for source and destination points
def create_dense_grid(top, bottom, left, right, target_top, target_bottom, target_left, target_right):
    h, w = len(left), len(top)  # Grid resolution based on input points
    src_grid_x = np.zeros((h, w), dtype='float32')
    src_grid_y = np.zeros((h, w), dtype='float32')
    dst_grid_x = np.zeros((h, w), dtype='float32')
    dst_grid_y = np.zeros((h, w), dtype='float32')

    for i in range(h):  # Rows
        src_row = np.linspace(left[i], right[i], w)
        dst_row = np.linspace(target_left[i], target_right[i], w)
        src_grid_x[i, :] = src_row[:, 0]
        src_grid_y[i, :] = src_row[:, 1]
        dst_grid_x[i, :] = dst_row[:, 0]
        dst_grid_y[i, :] = dst_row[:, 1]

    return src_grid_x, src_grid_y, dst_grid_x, dst_grid_y

# Compute dense grids
src_grid_x, src_grid_y, dst_grid_x, dst_grid_y = create_dense_grid(
    top=top, bottom=bottom, left=left, right=right,
    target_top=target_top, target_bottom=target_bottom,
    target_left=target_left, target_right=target_right
)

# Load the input image
input_image = cv2.imread('pic.png')  # Replace with your image filename

# Create the remapping arrays
map_x = np.interp(np.indices((rect_height, rect_width))[1], dst_grid_x.flatten(), src_grid_x.flatten()).astype('float32')
map_y = np.interp(np.indices((rect_height, rect_width))[0], dst_grid_y.flatten(), src_grid_y.flatten()).astype('float32')

# Remap the image
output_image = cv2.remap(input_image, map_x, map_y, interpolation=cv2.INTER_LINEAR)

# Save the result
cv2.imwrite('output.png', output_image)

# Display the result (optional)
cv2.imshow('Transformed Image', output_image)
cv2.waitKey(0)
cv2.destroyAllWindows()
