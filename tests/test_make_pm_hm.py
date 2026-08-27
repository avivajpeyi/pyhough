import numpy as np
import matplotlib.pyplot as plt

from pyhough import pm
from pyhough import hm


def test_make_pm_hm(outdir):
    # Use the same kind of slowly spinning-down CW as the tutorial.  This is
    # the post-Doppler-correction spectrogram, so its intrinsic track is linear.
    observation_time = 7 * 86400
    TFFT = 1800

    fmax = 100.1
    fmin = 100
    df = 1 / TFFT
    signal_f0 = 100.05
    signal_fdot = -2e-9
    signal_power = 12.0

    times = np.arange(0, observation_time, TFFT)
    freqs = np.arange(fmin, fmax, df)
    reference_time = observation_time / 2

    # Normalized SFT noise power is exponentially distributed.  Add a CW
    # whose power leaks between frequency bins according to the finite-FFT
    # sinc response instead of drawing a featureless noise-only spectrogram.
    rng = np.random.default_rng(12345)
    spec = rng.exponential(size=(len(freqs), len(times)))
    signal_freqs = signal_f0 + signal_fdot * (times - reference_time)
    for time_index, signal_freq in enumerate(signal_freqs):
        nearest_bin = np.searchsorted(freqs, signal_freq)
        local_bins = np.arange(max(0, nearest_bin - 2), min(len(freqs), nearest_bin + 3))
        offsets = (freqs[local_bins] - signal_freq) / df
        spec[local_bins, time_index] += signal_power * np.sinc(offsets) ** 2

    pm_times, pm_freqs, pm_pows, index = pm.make_peakmap_from_spectrogram(times, freqs, spec)

    assert len(pm_times) == len(pm_freqs)
    assert len(pm_freqs) == len(pm_pows)

    dsd = df / observation_time

    sdgrid = hm.make_sd_grid(signal_fdot, dsd)

    Nsds = len(sdgrid)

    Nf0 = int(np.ceil((np.max(pm_freqs) - np.min(pm_freqs)) / df))

    hmap = hm.hfdf_hough(pm_times, pm_freqs, TFFT, sdgrid, reference_time)

    assert np.shape(hmap) == (Nsds, Nf0)
    assert np.all(pm_freqs >= fmin)
    assert np.all(pm_freqs <= fmax)

    fbins = np.min(pm_freqs) + df * np.arange(Nf0)
    recovered_sd_index, recovered_f0_index = np.unravel_index(np.argmax(hmap), hmap.shape)
    frequency_error_bins = abs(fbins[recovered_f0_index] - signal_f0) / df
    spindown_error_bins = abs(sdgrid[recovered_sd_index] - signal_fdot) / dsd
    parameter_mismatch = np.hypot(frequency_error_bins, spindown_error_bins)

    # For a binary Hough count, detection strength is better described by a
    # critical ratio than by a chi-square goodness-of-fit.  Estimate the
    # noise count moments from the observed per-SFT peak probabilities.
    peak_probability = pm.calc_p0_empirical(np.ones(len(pm_times)), index, len(freqs))
    expected_noise_count = np.sum(peak_probability)
    noise_count_sigma = np.sqrt(np.sum(peak_probability * (1 - peak_probability)))
    recovered_count = hmap[recovered_sd_index, recovered_f0_index]
    critical_ratio = (recovered_count - expected_noise_count) / noise_count_sigma
    count_efficiency = recovered_count / len(times)

    assert parameter_mismatch <= np.hypot(2, 1)
    assert critical_ratio > 10
    assert count_efficiency > 0.8

    fig, (spectrogram_ax, peakmap_ax, hough_ax) = plt.subplots(
        1,
        3,
        figsize=(19, 5.5),
        constrained_layout=True,
    )
    times_days = (times - times[0]) / 86400
    spectrogram = spectrogram_ax.pcolormesh(
        times_days,
        freqs,
        spec,
        cmap='inferno',
        shading='auto',
        vmin=0,
        vmax=np.percentile(spec, 99.5),
    )
    fig.colorbar(spectrogram, ax=spectrogram_ax, label='normalized power')
    spectrogram_ax.plot(
        times_days,
        signal_freqs,
        color='cyan',
        linewidth=1.5,
        label='injected track',
    )
    spectrogram_ax.set(
        title='Normalized SFT power',
        xlabel='time (days)',
        ylabel='frequency (Hz)',
    )
    spectrogram_ax.legend(loc='upper right')

    pm.python_plot_triplets(
        (pm_times - pm_times[0]) / 86400,
        pm_freqs,
        pm_pows,
        '.',
        label='equalized power',
        ax=peakmap_ax,
    )
    peakmap_ax.plot(
        times_days,
        signal_freqs,
        color='cyan',
        linewidth=1.5,
        label='injected track',
    )
    peakmap_ax.set_title('Thresholded peakmap')
    peakmap_ax.legend(loc='upper right')

    hm.plot_hm(fbins, sdgrid, hmap, fmean=signal_f0, ax=hough_ax)
    hough_ax.scatter(
        signal_f0,
        signal_fdot,
        marker='x',
        s=80,
        linewidths=2,
        color='cyan',
        label='injected',
    )
    hough_ax.scatter(
        fbins[recovered_f0_index],
        sdgrid[recovered_sd_index],
        marker='+',
        s=100,
        linewidths=2,
        color='white',
        label='recovered',
    )
    hough_ax.set_title('Frequency-Hough recovery')
    hough_ax.legend(loc='upper right')
    hough_ax.text(
        0.98,
        0.03,
        (
            f"mismatch = {parameter_mismatch:.2f} bins\n"
            f"critical ratio = {critical_ratio:.1f}\n"
            f"count efficiency = {count_efficiency:.1%}\n"
            f"count = {recovered_count:.0f}/{len(times)}"
        ),
        transform=hough_ax.transAxes,
        ha='right',
        va='bottom',
        fontsize=9,
        bbox={'boxstyle': 'round', 'facecolor': 'white', 'alpha': 0.9},
    )
    fig.suptitle('Seeded continuous-wave injection and recovery')
    fig.savefig(outdir / "test_signal_recovery.png", dpi=150)
    plt.close(fig)
