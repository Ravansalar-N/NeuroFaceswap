import numpy as np
import math
import PIL

def postprocess(x):
    """[0,1] to uint8."""
    
    x = np.clip(255 * x, 0, 255)
    x = np.cast[np.uint8](x)
    return x

def tile(X, rows, cols):
    """Tile images for display."""
    tiling = np.zeros((rows * X.shape[1], cols * X.shape[2], X.shape[3]), dtype = X.dtype)
    for i in range(rows):
        for j in range(cols):
            idx = i * cols + j
            if idx < X.shape[0]:
                img = X[idx,...]
                tiling[
                        i*X.shape[1]:(i+1)*X.shape[1],
                        j*X.shape[2]:(j+1)*X.shape[2],
                        :] = img
    return tiling

def plot_batch(X, out_path, rows=None, cols=None):
    """
    Save batch of images tiled.
    
    Parameters:
        X: numpy array (N, H, W, C)
        out_path: path to save image
        rows: number of rows (optional)
        cols: number of columns (optional)
    """

    n_channels = X.shape[3]
    if n_channels > 3:
        X = X[:, :, :, np.random.choice(n_channels, size=3)]
    X = postprocess(X)
    N = X.shape[0]

    if rows is None or cols is None:
        rc = math.sqrt(N)
        rows = cols = math.ceil(rc)

    elif rows is None:
        rows = math.ceil(N / cols)

    elif cols is None:
        cols = math.ceil(N / rows)

    total_slots = rows * cols
    if N < total_slots:
        pad = np.zeros_like(X[0])
        pad = np.expand_dims(pad, axis=0)
        pad = np.repeat(pad, total_slots - N, axis=0)
        X = np.concatenate([X, pad], axis=0)

    canvas = tile(X, rows, cols)
    canvas = np.squeeze(canvas)

    PIL.Image.fromarray(canvas).save(out_path)
