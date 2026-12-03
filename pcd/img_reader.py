import struct
import zlib
import numpy as np


def read_png(filename):
    # =========================
    # Baca file PNG
    # =========================
    with open(filename, "rb") as f:
        data = f.read()

    PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"

    if data[:8] != PNG_SIGNATURE:
        raise ValueError("Not a PNG file")

    width = None
    height = None
    bit_depth = None
    color_type = None
    interlace = None

    idat_data = b""
    palette = None
    palette_alpha = None
    trns_data = None

    pos = 8

    # =========================
    # Membaca chunk PNG
    # =========================
    while pos < len(data):

        length = struct.unpack(
            ">I",
            data[pos:pos + 4]
        )[0]

        chunk_type = data[
            pos + 4:
            pos + 8
        ]

        chunk_data = data[
            pos + 8:
            pos + 8 + length
        ]

        pos += 12 + length

        if chunk_type == b"IHDR":

            (
                width,
                height,
                bit_depth,
                color_type,
                compression,
                filter_method,
                interlace
            ) = struct.unpack(
                ">IIBBBBB",
                chunk_data
            )

        elif chunk_type == b"PLTE":

            palette = np.frombuffer(
                chunk_data,
                dtype=np.uint8
            ).reshape(-1, 3)

        elif chunk_type == b"tRNS":

            trns_data = chunk_data

        elif chunk_type == b"IDAT":

            idat_data += chunk_data

        elif chunk_type == b"IEND":

            break

    # =========================
    # Validasi PNG
    # =========================
    if compression != 0:
        raise ValueError(
            "Unsupported PNG compression method"
        )

    if filter_method != 0:
        raise ValueError(
            "Unsupported PNG filter method"
        )

    if color_type not in [0, 2, 3, 4, 6]:
        raise ValueError(
            f"Unsupported PNG color type: {color_type}"
        )

    valid_bit_depth = {
        0: [1, 2, 4, 8, 16],
        2: [8, 16],
        3: [1, 2, 4, 8],
        4: [8, 16],
        6: [8, 16]
    }

    if bit_depth not in valid_bit_depth[color_type]:
        raise ValueError(
            f"Bit depth {bit_depth} tidak valid "
            f"untuk color type {color_type}"
        )

    if color_type == 3 and palette is None:
        raise ValueError(
            "Indexed PNG tidak memiliki PLTE chunk"
        )

    channels_map = {
        0: 1,
        2: 3,
        3: 1,
        4: 2,
        6: 4
    }

    channels = channels_map[color_type]

    bits_per_pixel = channels * bit_depth

    bytes_per_pixel = max(
        1,
        (bits_per_pixel + 7) // 8
    )

    raw = zlib.decompress(idat_data)

    # =========================
    # Paeth Predictor
    # =========================
    def paeth_predictor(a, b, c):

        p = a + b - c

        pa = abs(p - a)
        pb = abs(p - b)
        pc = abs(p - c)

        if pa <= pb and pa <= pc:
            return a
        elif pb <= pc:
            return b
        else:
            return c

    # =========================
    # Unfilter Row
    # =========================
    def unfilter_row(row, previous, filter_type, bpp):

        row = row.copy()

        length = len(row)

        if filter_type == 0:

            return row

        elif filter_type == 1:

            for x in range(length):

                left = (
                    row[x - bpp]
                    if x >= bpp
                    else 0
                )

                row[x] = (
                    int(row[x]) +
                    int(left)
                ) & 255

        elif filter_type == 2:

            for x in range(length):

                row[x] = (
                    int(row[x]) +
                    int(previous[x])
                ) & 255

        elif filter_type == 3:

            for x in range(length):

                left = (
                    row[x - bpp]
                    if x >= bpp
                    else 0
                )

                up = previous[x]

                predictor = (
                    int(left) +
                    int(up)
                ) // 2

                row[x] = (
                    int(row[x]) +
                    predictor
                ) & 255

        elif filter_type == 4:

            for x in range(length):

                left = (
                    row[x - bpp]
                    if x >= bpp
                    else 0
                )

                up = previous[x]

                upper_left = (
                    previous[x - bpp]
                    if x >= bpp
                    else 0
                )

                predictor = paeth_predictor(
                    int(left),
                    int(up),
                    int(upper_left)
                )

                row[x] = (
                    int(row[x]) +
                    predictor
                ) & 255

        else:

            raise ValueError(
                f"Unknown PNG filter: {filter_type}"
            )

        return row

    # =========================
    # Unpack Samples
    # =========================
    def unpack_samples(row, bit_depth, count):

        if bit_depth == 8:

            return row[:count].astype(np.uint16)

        elif bit_depth == 16:

            result = np.zeros(
                count,
                dtype=np.uint16
            )

            for i in range(count):

                high = row[i * 2]
                low = row[i * 2 + 1]

                result[i] = (
                    (int(high) << 8) |
                    int(low)
                )

            return result

        else:

            samples = np.zeros(
                count,
                dtype=np.uint16
            )

            mask = (1 << bit_depth) - 1

            index = 0

            for byte in row:

                shift = 8 - bit_depth

                while shift >= 0 and index < count:

                    samples[index] = (
                        int(byte) >> shift
                    ) & mask

                    index += 1
                    shift -= bit_depth

            return samples

    # =========================
    # Sample -> uint8
    # =========================
    def sample_to_uint8(value, bit_depth):

        if bit_depth == 16:

            return value >> 8

        elif bit_depth == 8:

            return value

        else:

            maximum = (1 << bit_depth) - 1

            return int(
                round(
                    value * 255 / maximum
                )
            )

    # =========================
    # Transparency
    # =========================
    gray_transparent = None
    rgb_transparent = None

    if trns_data is not None:

        if color_type == 0:

            if len(trns_data) >= 2:

                gray_transparent = struct.unpack(
                    ">H",
                    trns_data[:2]
                )[0]

        elif color_type == 2:

            if len(trns_data) >= 6:

                r = struct.unpack(
                    ">H",
                    trns_data[0:2]
                )[0]

                g = struct.unpack(
                    ">H",
                    trns_data[2:4]
                )[0]

                b = struct.unpack(
                    ">H",
                    trns_data[4:6]
                )[0]

                rgb_transparent = (r, g, b)

        elif color_type == 3:

            palette_alpha = (
                np.ones(
                    len(palette),
                    dtype=np.uint8
                ) * 255
            )

            palette_alpha[:len(trns_data)] = (
                np.frombuffer(
                    trns_data,
                    dtype=np.uint8
                )
            )

    # =========================
    # Convert row -> RGBA
    # =========================
    def row_to_rgba(
        row,
        width,
        color_type,
        bit_depth
    ):

        if color_type == 0:

            samples = unpack_samples(
                row,
                bit_depth,
                width
            )

            rgba = np.zeros(
                (width, 4),
                dtype=np.uint8
            )

            for x in range(width):

                gray = sample_to_uint8(
                    samples[x],
                    bit_depth
                )

                rgba[x, 0] = gray
                rgba[x, 1] = gray
                rgba[x, 2] = gray

                if (
                    gray_transparent is not None
                    and samples[x] == gray_transparent
                ):
                    rgba[x, 3] = 0
                else:
                    rgba[x, 3] = 255

            return rgba

        elif color_type == 2:

            samples = unpack_samples(
                row,
                bit_depth,
                width * 3
            )

            rgba = np.zeros(
                (width, 4),
                dtype=np.uint8
            )

            for x in range(width):

                r = samples[x * 3]
                g = samples[x * 3 + 1]
                b = samples[x * 3 + 2]

                rgba[x, 0] = sample_to_uint8(
                    r,
                    bit_depth
                )

                rgba[x, 1] = sample_to_uint8(
                    g,
                    bit_depth
                )

                rgba[x, 2] = sample_to_uint8(
                    b,
                    bit_depth
                )

                if (
                    rgb_transparent is not None
                    and (r, g, b) == rgb_transparent
                ):
                    rgba[x, 3] = 0
                else:
                    rgba[x, 3] = 255

            return rgba

        elif color_type == 3:

            indexes = unpack_samples(
                row,
                bit_depth,
                width
            )

            rgba = np.zeros(
                (width, 4),
                dtype=np.uint8
            )

            for x in range(width):

                index = int(indexes[x])

                if index >= len(palette):
                    raise ValueError(
                        "Palette index out of range"
                    )

                rgba[x, 0:3] = palette[index]

                if palette_alpha is not None:

                    if index < len(palette_alpha):
                        rgba[x, 3] = palette_alpha[index]
                    else:
                        rgba[x, 3] = 255

                else:

                    rgba[x, 3] = 255

            return rgba

        elif color_type == 4:

            samples = unpack_samples(
                row,
                bit_depth,
                width * 2
            )

            rgba = np.zeros(
                (width, 4),
                dtype=np.uint8
            )

            for x in range(width):

                gray = samples[x * 2]
                alpha = samples[x * 2 + 1]

                gray = sample_to_uint8(
                    gray,
                    bit_depth
                )

                alpha = sample_to_uint8(
                    alpha,
                    bit_depth
                )

                rgba[x, 0] = gray
                rgba[x, 1] = gray
                rgba[x, 2] = gray
                rgba[x, 3] = alpha

            return rgba

        elif color_type == 6:

            samples = unpack_samples(
                row,
                bit_depth,
                width * 4
            )

            rgba = np.zeros(
                (width, 4),
                dtype=np.uint8
            )

            for x in range(width):

                rgba[x, 0] = sample_to_uint8(
                    samples[x * 4],
                    bit_depth
                )

                rgba[x, 1] = sample_to_uint8(
                    samples[x * 4 + 1],
                    bit_depth
                )

                rgba[x, 2] = sample_to_uint8(
                    samples[x * 4 + 2],
                    bit_depth
                )

                rgba[x, 3] = sample_to_uint8(
                    samples[x * 4 + 3],
                    bit_depth
                )

            return rgba

    # =========================
    # Array hasil
    # =========================
    pixels = np.zeros(
        (height, width, 4),
        dtype=np.uint8
    )

    # =========================
    # Non-interlaced
    # =========================
    if interlace == 0:

        row_size = (
            width * bits_per_pixel + 7
        ) // 8

        pos = 0

        previous = np.zeros(
            row_size,
            dtype=np.uint8
        )

        for y in range(height):

            filter_type = raw[pos]

            pos += 1

            row = np.frombuffer(
                raw,
                dtype=np.uint8,
                count=row_size,
                offset=pos
            ).copy()

            pos += row_size

            row = unfilter_row(
                row,
                previous,
                filter_type,
                bytes_per_pixel
            )

            rgba_row = row_to_rgba(
                row,
                width,
                color_type,
                bit_depth
            )

            pixels[y] = rgba_row

            previous = row

    # =========================
    # Adam7 Interlacing
    # =========================
    elif interlace == 1:

        passes = [
            (0, 0, 8, 8),
            (4, 0, 8, 8),
            (0, 4, 4, 8),
            (2, 0, 4, 4),
            (0, 2, 2, 4),
            (1, 0, 2, 2),
            (0, 1, 1, 2)
        ]

        pos = 0

        for (
            start_x,
            start_y,
            step_x,
            step_y
        ) in passes:

            pass_width = (
                0
                if width <= start_x
                else (
                    width - start_x +
                    step_x - 1
                ) // step_x
            )

            pass_height = (
                0
                if height <= start_y
                else (
                    height - start_y +
                    step_y - 1
                ) // step_y
            )

            if pass_width == 0 or pass_height == 0:
                continue

            pass_row_size = (
                pass_width * bits_per_pixel + 7
            ) // 8

            pass_previous = np.zeros(
                pass_row_size,
                dtype=np.uint8
            )

            for py in range(pass_height):

                filter_type = raw[pos]

                pos += 1

                row = np.frombuffer(
                    raw,
                    dtype=np.uint8,
                    count=pass_row_size,
                    offset=pos
                ).copy()

                pos += pass_row_size

                row = unfilter_row(
                    row,
                    pass_previous,
                    filter_type,
                    bytes_per_pixel
                )

                rgba_row = row_to_rgba(
                    row,
                    pass_width,
                    color_type,
                    bit_depth
                )

                y = start_y + py * step_y

                x_positions = (
                    start_x +
                    np.arange(pass_width) * step_x
                )

                pixels[
                    y,
                    x_positions
                ] = rgba_row

                pass_previous = row

    else:

        raise ValueError(
            f"Unknown interlace method: {interlace}"
        )

    return pixels

def get_color_depth(img):
    bits_per_channel = img.dtype.itemsize * 8

    if img.ndim == 2:
        channels = 1

    elif img.ndim == 3:
        channels = img.shape[2]
    else:
        raise ValueError("Unsupported image array")

    return bits_per_channel * channels

def write_to_file(arr,filename):
    with open(f"{filename}.txt",'w') as f:
        y,x = arr.shape[:2]
        f.write(f"Resolusi: {x}x{y}\n")
        f.write(f"Color Depth: {get_color_depth(arr)}\n\n")
        print(y,x)
        for  i in range(y):
            for  j in range(x):
                f.write(f"[{','.join(format(v,'03d') for v in arr[i][j])}] ")
            f.write("\n")

def write_to_file2d(arr,filename):
    with open(f"{filename}.txt",'w') as f:
        y,x = arr.shape[:2]
        f.write(f"Resolusi: {x}x{y}\n")
        f.write(f"Color Depth: {get_color_depth(arr)}\n\n")
        print(y,x)
        for  i in range(y):
            for  j in range(x):
                f.write(f"[{arr[i][j]}] ")
            f.write("\n")

def compressed_file_write(arr,filename):
    with open(f"{filename}.txt",'w') as f:
        len = arr.shape[0]
        for  i in range(len):
            f.write(f"[{str(arr[i])}] ") 
            if((i + 1)%1000==0):
                f.write(f"\n")