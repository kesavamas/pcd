import numpy as np

def to_gray(img):
    imgGray = img.copy().astype('uint32')
    y,x = imgGray.shape[:2]
    new_gray = np.zeros((y, x), dtype=np.uint8)

    for i in range(y):
        for j in range(x):
            avg =   (imgGray[i][j][0] + imgGray[i][j][1] + imgGray[i][j][2]) / 3
            new_gray[i][j] = avg

    new_gray = np.clip(new_gray, 0, 255).astype(np.uint8)
    return new_gray


def convert_to_binary(img,threshold,threshold2=256):
    h, w = img.shape[:2]
    new_img = np.zeros((h,w),dtype='uint8')
    for i in range(h):
        for j in range(w):
            r, g, b = np.array(img[i][j][:3]).astype('uint32')
            gray = (r + g + b) / 3
            if(gray >= threshold and gray < threshold2):
                new_img[i][j] = 0

            else:
                new_img[i][j] = 1



    return new_img

