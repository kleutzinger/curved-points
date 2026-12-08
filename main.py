import os
import cv2
import numpy as np
import yaml
import click
from scipy.interpolate import Akima1DInterpolator


def parse_curve(curve_data):
    """Parse a list of points into a numpy array."""
    return np.array([[point['x'], point['y']] for point in curve_data], dtype=np.float32)


def interpolate_curve(points, num=100):
    """Interpolate a curve using Akima1DInterpolator."""
    x, y = points[:, 0], points[:, 1]
    # Parameterize by chord length so unevenly spaced clicks don't stretch the image
    seg = np.hypot(np.diff(x), np.diff(y))
    t = np.concatenate([[0], np.cumsum(seg)]) / seg.sum()
    interp_x = Akima1DInterpolator(t, x)
    interp_y = Akima1DInterpolator(t, y)
    t_new = np.linspace(0, 1, num)
    return np.stack([interp_x(t_new), interp_y(t_new)], axis=-1)


def map_curved_to_rectangular(top_curve, right_curve, bottom_curve, left_curve, corners, output_width, output_height):
    """Map points from a curved region to a rectangular grid, ensuring proper alignment of all edges.

    Two stages:
      1. A perspective transform (homography) from the 4 observed corners to the
         unit square. This undoes the camera angle, so the far side of the screen
         gets stretched back to its true size.
      2. A Coons patch in that rectified space, using the four curved edges to
         undo the remaining CRT curvature.
    Output pixels are mapped through the Coons patch, then back through the
    inverse homography to find where to sample the original photo.
    """
    src_corners = np.array([corners['top_left'], corners['top_right'],
                            corners['bottom_right'], corners['bottom_left']], dtype=np.float32)
    unit_square = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32)
    to_rectified = cv2.getPerspectiveTransform(src_corners, unit_square)
    to_photo = np.linalg.inv(to_rectified)

    def rectify(points):
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(pts, to_rectified).reshape(-1, 2)

    # The corners land exactly on the unit square's corners after rectifying
    tl, tr = np.array([0.0, 0.0]), np.array([1.0, 0.0])
    bl, br = np.array([0.0, 1.0]), np.array([1.0, 1.0])

    # Include corners in the curves. Every edge must run in the same direction
    # as the output axis it maps to: top/bottom left->right, left/right top->bottom.
    # In the YAML, bottom points run right->left and left points run bottom->top.
    top_curve = np.vstack([tl, rectify(top_curve), tr])
    bottom_curve = np.vstack([bl, rectify(bottom_curve)[::-1], br])
    left_curve = np.vstack([tl, rectify(left_curve)[::-1], bl])
    right_curve = np.vstack([tr, rectify(right_curve), br])

    # Interpolate each curve: top(u), bottom(u), left(v), right(v)
    top_interp = interpolate_curve(top_curve, num=output_width)
    bottom_interp = interpolate_curve(bottom_curve, num=output_width)
    left_interp = interpolate_curve(left_curve, num=output_height)
    right_interp = interpolate_curve(right_curve, num=output_height)

    # Coons patch: blend all four edges, then subtract the bilinear corner blend
    # so the corners aren't counted twice.
    u = np.linspace(0, 1, output_width)[None, :, None]   # (1, W, 1)
    v = np.linspace(0, 1, output_height)[:, None, None]  # (H, 1, 1)
    top = top_interp[None, :, :]
    bottom = bottom_interp[None, :, :]
    left = left_interp[:, None, :]
    right = right_interp[:, None, :]

    ruled_tb = (1 - v) * top + v * bottom
    ruled_lr = (1 - u) * left + u * right
    bilinear = ((1 - u) * (1 - v) * tl + u * (1 - v) * tr
                + (1 - u) * v * bl + u * v * br)
    surface = ruled_tb + ruled_lr - bilinear

    # Back from rectified space into the original photo's pixel coordinates
    photo = cv2.perspectiveTransform(surface.reshape(-1, 1, 2), to_photo)
    photo = photo.reshape(output_height, output_width, 2)

    return photo[..., 0].astype(np.float32), photo[..., 1].astype(np.float32)


@click.command()
@click.option('--yaml_path', default='~/.local/share/love/curved-points/crt_points.yaml',
              help='Path to the YAML file containing curve points.')
@click.option('--image_path', default='pic.png',
              help='Path to the input image.')
@click.option('--output_path', default='output.png',
              help='Path to save the corrected output image.')
def main(yaml_path, image_path, output_path):
    """Main function to correct the curved image."""
    # Expand user paths
    yaml_path = os.path.expanduser(yaml_path)
    image_path = os.path.expanduser(image_path)
    output_path = os.path.expanduser(output_path)

    # Load the YAML data
    with open(yaml_path, 'r') as yaml_file:
        data = yaml.safe_load(yaml_file)

    # Load the input image
    original_image = cv2.imread(image_path)
    if original_image is None:
        print(f"Error: Unable to load image at {image_path}")
        return
    h, w, _ = original_image.shape

    # Parse corners
    corners = {k: np.array([v['x'], v['y']]) for k, v in data['corners'].items()}

    # Parse curves
    top_curve = parse_curve(data['top'])
    right_curve = parse_curve(data['right'])
    bottom_curve = parse_curve(data['bottom'])
    left_curve = parse_curve(data['left'])

    # Output resolution
    output_width, output_height = 876, 720

    # Map curved space to rectangular space
    x_in, y_in = map_curved_to_rectangular(
        top_curve, right_curve, bottom_curve, left_curve, corners,
        output_width, output_height
    )

    # Use cv2.remap to warp the image
    x_in = x_in.astype(np.float32)
    y_in = y_in.astype(np.float32)
    warped_image = cv2.remap(original_image, x_in, y_in, interpolation=cv2.INTER_LINEAR)

    # Save or display the output
    cv2.imwrite(output_path, warped_image)
    print(f"Corrected image saved to {output_path}")


if __name__ == "__main__":
    main()
