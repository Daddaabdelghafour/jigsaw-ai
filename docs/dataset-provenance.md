# Dataset provenance: Oxford-IIIT Pet

- **Dataset:** Oxford-IIIT Pet, 37 cat and dog breeds, roughly 200 images per breed.
- **Official source and download:** [Oxford VGG dataset page](https://www.robots.ox.ac.uk/~vgg/data/pets/); official image archive URL used by the downloader: `https://thor.robots.ox.ac.uk/pets/images.tar.gz`.
- **License stated by the official page:** Creative Commons Attribution-ShareAlike 4.0 International (CC BY-SA 4.0). The page states that copyright remains with the original image owners.
- **Use in this project:** local development and model experiments as source images for synthetic 3×3 puzzles. Generated tiles inherit source image rights; do not redistribute images, tiles, or derived datasets without reviewing the applicable terms and attribution obligations.
- **Retrieval:** `jigsaw-ai download-oxford-pets` downloads from the official HTTPS endpoint and safely extracts the images. Local archive and image files are stored under ignored `data/raw/` and are not committed.
- **Attribution:** Parkhi, O. M., Vedaldi, A., Zisserman, A., and Jawahar, C. V. “Cats and Dogs.” IEEE Conference on Computer Vision and Pattern Recognition, 2012. See the [official publication link](https://www.robots.ox.ac.uk/~vgg/publications/2012/parkhi12a/).

License and copyright information is recorded from the official dataset page; this file is not legal advice. Before distributing model weights, generated data, or any bundled images, re-check the dataset terms and rights for the individual image content.
