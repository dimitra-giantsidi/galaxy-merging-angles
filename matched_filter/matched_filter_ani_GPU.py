#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Jun 21 12:33:53 2022

@author: Ani
Note- this is directly converted from an IDL routine that Burçin Mutlu-Pakdil 
      had provided to me on 04/22/22

Note- bug fixes by Ben in 2025-26

Note- adapted to work on the GPU by Dimitra in 2026-27
"""
import os
import numpy
# import random
import matplotlib.pyplot as plt
from astropy.convolution import Gaussian2DKernel, convolve
# from astropy.io import fits
from astropy.table import Table
from astropy.io import fits
from astropy import stats
import cupy as cp
from cupyx.scipy.ndimage import gaussian_filter

def get_xposvector(xarcmin_min, xarcmin_max, pixsize):
    """
    ;pixsize should be input in arcmin
    """
    print("x min ", xarcmin_min)
    print("x max ", xarcmin_max)
    xarray_out = numpy.arange(xarcmin_min+0.5*pixsize, xarcmin_max, pixsize)
    return xarray_out

def get_yposvector(xarcmin_min, xarcmin_max, pixsize):
    """
    ;pixsize should be input in arcmin
    """
    print("y min ", xarcmin_min)
    print("y max ", xarcmin_max)
    xarray_out = numpy.arange(xarcmin_min+0.5*pixsize, xarcmin_max, pixsize)
    return xarray_out

def mk_norm_backcmd(field, catalog, rmaglim=26.0, plot=False,
                    RAkey='c1', DECkey='c2', gmagkey='gmag', rmagkey='rmag',
                    agmagkey='Ag', armagkey='Ar', pix=90., chunk=2_000_000):
    pixelsize = pix
    rbin = grbin = 0.15
    grmin, grmax = -0.5, 1.5
    rmin, rmax = 18.0001, rmaglim
    gr_edges = numpy.arange(grmin, grmax, grbin)
    r_edges = numpy.arange(rmin, rmax, rbin)
    bckrad = 120.0

    with fits.open(catalog, memmap=True) as hdul:
        data = hdul[1].data
        n = len(data)
        ra_col, dec_col = data[RAkey], data[DECkey]
        g_col, ag_col = data[gmagkey], data[agmagkey]
        r_col, ar_col = data[rmagkey], data[armagkey]

        # pass 1: field extent (for the background centre)
        ra_min = dec_min = numpy.inf
        ra_max = dec_max = -numpy.inf
        for s in range(0, n, chunk):
            ra = numpy.asarray(ra_col[s:s+chunk], dtype=numpy.float64)
            dec = numpy.asarray(dec_col[s:s+chunk], dtype=numpy.float64)
            ra_min, ra_max = min(ra_min, ra.min()), max(ra_max, ra.max())
            dec_min, dec_max = min(dec_min, dec.min()), max(dec_max, dec.max())
        midpoint_ra = 0.5 * (ra_min + ra_max)
        midpoint_dec = 0.5 * (dec_min + dec_max)
        cosd = numpy.cos(numpy.deg2rad(midpoint_dec))

        # pass 2: select background stars and accumulate the CMD histogram
        counts = numpy.zeros((len(gr_edges) - 1, len(r_edges) - 1))
        back_num = 0
        for s in range(0, n, chunk):
            sl = slice(s, s + chunk)
            x = 60.0 * (numpy.asarray(ra_col[sl], dtype=numpy.float64) - midpoint_ra) * cosd
            y = 60.0 * (numpy.asarray(dec_col[sl], dtype=numpy.float64) - midpoint_dec)
            idx = (x * x + y * y) > bckrad ** 2
            g = numpy.asarray(g_col[sl], dtype=numpy.float64)[idx] - numpy.asarray(ag_col[sl], dtype=numpy.float64)[idx]
            r = numpy.asarray(r_col[sl], dtype=numpy.float64)[idx] - numpy.asarray(ar_col[sl], dtype=numpy.float64)[idx]
            h, _, _ = numpy.histogram2d(g - r, r, bins=[gr_edges, r_edges])
            counts += h
            back_num += len(r)

    areaback = (600 * 600) - (numpy.pi * bckrad * bckrad)
    areapixel = pixelsize * pixelsize
    backstars = counts.T / (areaback / areapixel)
    print('Total number of stars in background CMD')
    print(numpy.sum(backstars))
    return backstars
    
def mk_norm_objcmd_gd(field, sourcefile, rmaglim = 26.0, plot=False):
    '''
    This is the signal file. You can create a signal file by populating a
    stellar population from an isochrone and its luminosity function.
    This is basically the cmd space which the code will try to match.
    '''
    
    sourcefile = Table.read(sourcefile, format='ascii')
    gminr_mock = sourcefile['grcol']
    r_mock = sourcefile['rmag']
    
    rbin = 0.15
    grbin = 0.15
    grmin=-0.5
    grmax=1.5
    rmin=18.0001
    rmax=rmaglim
    
    stars, xedges, yedges = numpy.histogram2d(gminr_mock, r_mock, bins = [numpy.arange(grmin, grmax, grbin), \
                                                          numpy.arange(rmin, rmax, rbin)], \
                                                  range = [[grmin, grmax], [rmin, rmax]])
    stars = stars.T
    stars = stars/numpy.sum(stars)
    print('Total number of signal CMD')
    print(numpy.sum(stars))
    
    if plot:
        fig, axarr = plt.subplots(1, 2, figsize = (10, 5))
        axarr[0].scatter(gminr_mock, r_mock, s = 1)
        axarr[0].set_xlim([grmin, grmax])
        axarr[0].set_ylim([rmin, rmax])
        axarr[0].set_xlabel(r'$g-r$')
        axarr[0].set_ylabel(r'$r$')
        axarr[0].invert_yaxis()
        
        axarr[1].imshow(stars[::-1, :], extent=[xedges[0], xedges[-1], \
                                                yedges[0], yedges[-1]], aspect="auto")
        axarr[1].set_xlim([grmin, grmax])
        axarr[1].set_ylim([rmin, rmax])
        axarr[1].set_xlabel(r'$g-r$')
        axarr[1].set_ylabel(r'$r$')
        axarr[1].invert_yaxis()
        plt.show()
        # plt.savefig('../plots/storm_4096_3/' + field + '_sigmalmap.png', bbox_inches='tight')
        # plt.close()
    
    return stars

def matched_filter_gpu(
    objcmd,
    backcmd,
    my_save_path,
    field,
    catalog,
    rmaglim=26.0,
    plot=False,
    RAkey="c1",
    DECkey="c2",
    gmagkey="gmag",
    rmagkey="rmag",
    agmagkey="Ag",
    armagkey="Ar",
    pix=90.0,
    pdist=60.0,
    sigma_smooth=0.7):

    pixelsize = pix
    magbin = 0.15

    # Copy backcmd so repeated calls across angles do not mutate the caller's array
    back_gpu = cp.asarray(backcmd, dtype=cp.float64).copy()
    obj_gpu = cp.asarray(objcmd, dtype=cp.float64)

    yo = back_gpu < 1.0e-7
    if cp.any(yo):
        back_gpu[yo] = cp.mean(back_gpu) / 10.0

    wghtcmd_gpu = obj_gpu / back_gpu
    termtwo = float(magbin * magbin * cp.sum(obj_gpu))
    denom = float(magbin * magbin * cp.sum(wghtcmd_gpu * obj_gpu))

    rbin = 0.15
    grbin = 0.15
    grmin, grmax = -0.5, 1.5
    rmin, rmax = 18.0001, rmaglim
    gr_edges = numpy.arange(grmin, grmax, grbin)
    r_edges = numpy.arange(rmin, rmax, rbin)
    ngr = len(gr_edges) - 1
    nr = len(r_edges) - 1

    xvec_pos = get_xposvector(-pdist, pdist, pixelsize)
    yvec_pos = get_yposvector(-pdist, pdist, pixelsize)
    xels = len(xvec_pos)
    yels = len(yvec_pos)

    x_min_bound = xvec_pos[0] - 0.5 * pixelsize
    x_max_bound = xvec_pos[-1] + 0.5 * pixelsize
    y_min_bound = yvec_pos[0] - 0.5 * pixelsize
    y_max_bound = yvec_pos[-1] + 0.5 * pixelsize

    RA_0 = 0.0
    DEC_0 = 0.0
    cosd = numpy.cos(numpy.deg2rad(DEC_0))
    chunk = 2_000_000
    xs, ys, grs, rs = [], [], [], []
    with fits.open(catalog, memmap=True) as hdul:
        data = hdul[1].data
        n = len(data)
        ra_c, dec_c = data[RAkey], data[DECkey]
        g_c, ag_c = data[gmagkey], data[agmagkey]
        r_c, ar_c = data[rmagkey], data[armagkey]
        for s in range(0, n, chunk):
            sl = slice(s, s + chunk)
            X = 60.0 * (numpy.asarray(ra_c[sl], dtype=numpy.float64) - RA_0) * cosd
            Y = 60.0 * (numpy.asarray(dec_c[sl], dtype=numpy.float64) - DEC_0)
            # spatial cut first, so the magnitude columns are only read for survivors
            m = (X > x_min_bound) & (X < x_max_bound) & (Y > y_min_bound) & (Y < y_max_bound)
            if not m.any():
                continue
            g = numpy.asarray(g_c[sl], dtype=numpy.float64)[m] - numpy.asarray(ag_c[sl], dtype=numpy.float64)[m]
            r = numpy.asarray(r_c[sl], dtype=numpy.float64)[m] - numpy.asarray(ar_c[sl], dtype=numpy.float64)[m]
            gr = g - r
            k = (gr >= gr_edges[0]) & (gr < gr_edges[-1]) & (r >= r_edges[0]) & (r < r_edges[-1])
            xs.append(X[m][k]); ys.append(Y[m][k]); grs.append(gr[k]); rs.append(r[k])

    x_g = cp.asarray(numpy.concatenate(xs))
    y_g = cp.asarray(numpy.concatenate(ys))
    gr_g = cp.asarray(numpy.concatenate(grs))
    r_g = cp.asarray(numpy.concatenate(rs))

    # Map each star to (ix, iy) spatial pixel and (igr, ir) CMD bin on GPU
    ix = cp.clip(((x_g - x_min_bound) / pixelsize).astype(cp.int32), 0, xels - 1)
    iy = cp.clip(((y_g - y_min_bound) / pixelsize).astype(cp.int32), 0, yels - 1)
    igr = cp.clip(((gr_g - gr_edges[0]) / grbin).astype(cp.int32), 0, ngr - 1)
    ir = cp.clip(((r_g - r_edges[0]) / rbin).astype(cp.int32), 0, nr - 1)

    # Note: numpy histogram2d uses (gr, r) then .T -> shape (nr, ngr)
    cmd_weights_per_star = wghtcmd_gpu[ir, igr]
    pixel_flat_idx = ix * yels + iy
    termone_flat = cp.bincount(pixel_flat_idx, weights=cmd_weights_per_star, minlength=xels * yels) * (magbin * magbin)

    mapp_gpu = ((termone_flat.reshape(xels, yels) - termtwo) / denom)

    # 2D Gaussian smoothing on GPU
    smoothmap_gpu = gaussian_filter(mapp_gpu, sigma=sigma_smooth, mode="reflect")
    smoothmap = cp.asnumpy(smoothmap_gpu)

    mean, median, sigma = stats.sigma_clipped_stats(smoothmap, sigma=2, maxiters=4)
    clipped_data = stats.sigma_clip(smoothmap, sigma=2, maxiters=4)

    if plot:
        plt.figure()
        plt.hist(numpy.ravel(clipped_data[clipped_data.mask]), label="Object")
        plt.hist(numpy.ravel(clipped_data[~clipped_data.mask]), label="Sky")
        plt.gca().set_yscale("log")
        plt.ylabel("N", fontsize=15)
        plt.xlabel("Counts", fontsize=15)
        plt.legend(fontsize=15)
        plt.legend(fontsize=15)
        plt.show()
        plt.close()

    print("Sigma in smoothed stellar counts " + str(sigma))
    print("Mean in smoothed stellar countrs " + str(mean))

    sig_array = ((smoothmap - median) / sigma).T

    plt.figure()
    plt.imshow(sig_array[::-1, :], extent=[-pdist, pdist, -pdist, pdist], cmap="gray_r", vmin=-15, vmax=30)
    plt.xlabel(r"$\Delta$x (arcmin)")
    plt.ylabel(r"$\Delta$y (arcmin)")

    hdu = fits.PrimaryHDU(sig_array)
    hdu.header["SRC_ID"] = str(my_save_path)
    hdu.writeto(my_save_path, overwrite=True)

    plt.show()
    plt.close()