"""Interactive segmentation by dictionary-based label propagation.

A sparse annotation of a few slices is spread to every slice through a dictionary of
image features (Dahl and Dahl, "Dictionary based image segmentation", SCIA 2015;
Dahl et al., "Content-based propagation of user markings for interactive segmentation
of patterned images", arXiv:1809.02226). The method, in 2D, slice by slice:

1. every pixel gets a feature vector of Gaussian derivatives (:mod:`.features`);
2. the features are clustered by a tree of k-means (:mod:`.kmtree`), and every pixel is
   assigned to a leaf of the tree;
3. each pair (leaf, offset in a ``p x p`` patch) collects the labels found at that offset
   from the pixels assigned to the leaf, and spreads them back the same way
   (:mod:`.propagation`), giving a probability for every class at every pixel.

:class:`.segmenter.Segmenter` ties these together for a stack of slices with a mask,
e.g. a region of interest (:func:`.segmenter.from_roi`).

This is an independent implementation of the published method in numpy, scipy and numba.
"""

__all__: list[str] = []
