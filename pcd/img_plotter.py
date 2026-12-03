import numpy as np
import matplotlib.pyplot as plt 

def plot_img(img):
    x = np.arange(256)
    fig, (ax1, ax2) = plt.subplots(
        figsize=(10, 4), nrows=1, ncols=2,
        gridspec_kw={'width_ratios': [1, 1.3]}
    )

    redbin   = np.bincount(img[:,:,0].ravel(), minlength=256)
    greenbin = np.bincount(img[:,:,1].ravel(), minlength=256)
    bluebin  = np.bincount(img[:,:,2].ravel(), minlength=256)

    ax1.imshow(img)
    ax1.axis('off')

    ax2.plot(x, redbin,   color='red',   label='Red')
    ax2.plot(x, greenbin, color='green', label='Green')
    ax2.plot(x, bluebin,  color='blue',  label='Blue')

    ax2.set_xlim(0, 255)
    ax2.set_box_aspect(0.5)   # tinggi axes = 0.5 x lebarnya
    ax2.legend()
    # ax2.set_xlabel('Pixel Value')
    # ax2.set_ylabel('Frequency')
    # ax2.set_title('Color Image Histogram')

    plt.tight_layout()
    plt.show()

def plot_img_single(img):
    x = np.arange(0,256)
    redbin = np.bincount(img[:,:,0].flatten(),minlength=256)
    greenbin = np.bincount(img[:,:,1].flatten(),minlength=256)
    bluebin = np.bincount(img[:,:,2].flatten(),minlength=256)

    plt.plot(x,redbin,color='green',label='Red')
    plt.plot(x,greenbin,color='blue',label='Green')
    plt.plot(x,bluebin,color='red',label='Blue')
    plt.legend()
    # plt.xlabel('Pixel Value')
    # plt.ylabel('Frequency')
    # plt.title('Color Image Histogram')
    # plt.show()

    plt.show()

def grayscale_histogram(img):
    x = np.arange(256)

    graybin = np.bincount(img.flatten(), minlength=256)
    fig, (ax1,ax2) = plt.subplots(figsize=(10, 4),nrows=1,ncols=2)

    ax1.imshow(img, cmap='gray')
    ax1.axis('off')

    ax2.plot(x, graybin, color='gray')
    # ax2.set_xlabel('Pixel Intensity')
    # ax2.set_ylabel('Frequency')
    # ax2.set_title('Grayscale Histogram')
    plt.xlim(0, 255)
    plt.show()

def grayscale_histogram_single(img):
    x = np.arange(256)

    graybin = np.bincount(img.flatten(), minlength=256)

    plt.plot(x, graybin, color='gray')
    # plt.xlabel('Pixel Intensity')
    # plt.ylabel('Frequency')
    # plt.title('Grayscale Histogram')
    plt.xlim(0, 255)
    plt.show()


def binary_histogram(img):
    # Pastikan hanya memiliki nilai 0 dan 1
    binary = (img > 0).astype(np.uint8)

    fig, (ax1, ax2) = plt.subplots(figsize=(10, 4), nrows=1, ncols=2)
    ax1.imshow(binary, cmap='gray')
    ax1.axis('off')

    x = np.array([0, 1])
    bin_count = np.bincount(binary.flatten(), minlength=2)
    plt.tight_layout()
    plt.tight_layout(pad=2.0)
    ax2.bar(x, bin_count, width=0.5)
    ax2.set_xticks([0, 1])
    # ax2.set_xlabel('Pixel Value')
    # ax2.set_ylabel('Frequency')
    # ax2.set_title('Binary Image Histogram')
    plt.show()

def binary_histogram_single(img):
    # Pastikan hanya memiliki nilai 0 dan 1
    binary = (img > 0).astype(np.uint8)

    x = np.array([0, 1])
    bin_count = np.bincount(binary.flatten(), minlength=2)

    plt.bar(x, bin_count, width=0.5)
    plt.xticks([0, 1])
    # plt.xlabel('Pixel Value')
    # plt.ylabel('Frequency')
    # plt.title('Binary Image Histogram')
    plt.show()