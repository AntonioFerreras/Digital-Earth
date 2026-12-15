CRF data from https://www.cs.columbia.edu/CAVE/software/softlib/dorf.php
Reformatted DoRF tables taken from https://github.com/tizian/tonemapper/blob/master/data/DoRF/

Modern digital camera curves (Canon-EOS-5D-Mark-II, Fujifilm-X100T, Leica-Like,
Nikon-D750, Olympus-E-M10-II, Sony-Alpha, Sony-RX100M2) are evaluated from
darktable's src/iop/basecurve.c presets (GPL v3, https://github.com/darktable-org/darktable)
using monotone cubic Hermite (PCHIP) interpolation followed by the sRGB OETF.
