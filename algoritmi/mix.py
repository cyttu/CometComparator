import cv2
from matplotlib import pyplot as plt
import numpy as np
from scipy.signal import find_peaks
from matplotlib.widgets import Slider, RadioButtons
import matplotlib.gridspec as gridspec

def remove_high_contrast_noise(img, kernel_size=25, 
                               y_start=0, threshold_start=1.0, 
                               y_end=None, threshold_end=20.0):
    h, w = img.shape
    if y_end is None:
        y_end = h - 1

    mean = cv2.blur(img, (kernel_size, kernel_size))
    mean_sq = cv2.blur(img**2, (kernel_size, kernel_size))
    local_std = np.sqrt(np.maximum(mean_sq - mean**2, 0))
    
    threshold_profile = np.empty(h, dtype=np.float32)
    threshold_profile[:y_start] = threshold_start
    
    if y_end > y_start:
        ramp_len = y_end - y_start + 1
        threshold_profile[y_start:y_end+1] = np.linspace(threshold_start, threshold_end, ramp_len)
    else:
        threshold_profile[y_start] = threshold_start
        
    threshold_profile[y_end+1:] = threshold_end
    threshold_matrix = threshold_profile[:, np.newaxis]
    
    mask = local_std > threshold_matrix
    y_ramp = np.linspace(0, 1, h)[:, np.newaxis]
    weight = 1.0 - y_ramp
    
    effective_mask = mask.astype(np.float32) * weight
    cleaned = img * (1.0 - effective_mask) + mean * effective_mask
    
    return np.clip(cleaned, 0, 255).astype(np.uint8)

def paired_peaks(photo_profile, model_profile):
    model_peaks, _ = find_peaks(model_profile,
                             prominence=(np.max(model_profile) - np.min(model_profile)) // 4)

    find_dist = photo_profile.shape[0] // 20
    photo_peaks = np.zeros_like(model_peaks)
    for i, peak_pos in enumerate(model_peaks):
        left = max(0, peak_pos - find_dist)
        right = min(photo_profile.shape[0], peak_pos + find_dist)
        search_window = photo_profile[left:right]
        found, _ = find_peaks(search_window)
        
        found += left 
        min_dist = photo_profile.shape[0]
        closest = left
        for found_pos in found:
            d = abs(found_pos - peak_pos)
            if d < min_dist:
                min_dist = d
                closest = found_pos
        photo_peaks[i] = closest

    return photo_peaks, model_peaks

# --- NUOVI METodi di COMPARAZIONE PER UN SINGOLO RAGGIO ---
def compare_cross_correlation(p1, p2):
    """Metodo 2: Cross-Correlazione normalizzata"""
    if np.std(p1) < 1e-5 or np.std(p2) < 1e-5:
        return 0.0, [], []
    corr = np.correlate(p1 - np.mean(p1), p2 - np.mean(p2), mode='full')
    norm = np.std(p1) * np.std(p2) * len(p1)
    max_corr = np.max(corr) / norm if norm > 0 else 0.0
    return float(np.clip(max_corr, -1.0, 1.0)), [], []

def compare_inter_peak_spacing(p1, p2):
    """Metodo 3: Spaziatura Inter-Picco (Invariante geometrico)"""
    p_pk1, _ = find_peaks(p1, prominence=(np.max(p1)-np.min(p1))//5)
    p_pk2, _ = find_peaks(p2, prominence=(np.max(p2)-np.min(p2))//5)
    
    if len(p_pk1) < 2 or len(p_pk2) < 2:
        return 0.0, p_pk1, p_pk2
    
    spacings1 = np.diff(p_pk1)
    spacings2 = np.diff(p_pk2)
    
    min_len = min(len(spacings1), len(spacings2))
    if min_len == 0:
        return 0.0, p_pk1, p_pk2
        
    s1 = spacings1[:min_len]
    s2 = spacings2[:min_len]
    if np.std(s1) > 1e-5 and np.std(s2) > 1e-5:
        c = np.corrcoef(s1, s2)[0, 1]
        return (0.0 if np.isnan(c) else float(c)), p_pk1, p_pk2
    return 0.0, p_pk1, p_pk2

def compare_fft_spectrum(p1, p2):
    """Metodo 4: Analisi Spettrale FFT"""
    f1 = np.abs(np.fft.rfft(p1 - np.mean(p1)))
    f2 = np.abs(np.fft.rfft(p2 - np.mean(p2)))
    if np.std(f1) > 1e-5 and np.std(f2) > 1e-5:
        c = np.corrcoef(f1, f2)[0, 1]
        return (0.0 if np.isnan(c) else float(c)), [], []
    return 0.0, [], []

def compare_dtw_approx(p1, p2):
    """Metodo 5: Dynamic Time Warping semplificato via Matrice di Costo"""
    n, m = len(p1), len(p2)
    cost_matrix = np.abs(p1[:, None] - p2[None, :])
    # Approccio semplificato basato sul percorso minimo medio
    path_costs = np.min(cost_matrix, axis=1)
    similarity = 1.0 / (1.0 + np.mean(path_costs))
    return float(similarity), [], []


def evaluate_method(p1, p2, method_name):
    """Seleziona il metodo in base alla scelta dell'utente"""
    if method_name == "Paired Peaks":
        pk1, pk2 = paired_peaks(p1, p2)
        if len(pk1) > 1 and len(pk2) > 1 and np.std(p1[pk1]) > 1e-5 and np.std(p2[pk2]) > 1e-5:
            score = np.corrcoef(p1[pk1], p2[pk2])[0, 1]
            return 0.0 if np.isnan(score) else score, pk1, pk2
        return 0.0, pk1, pk2
    elif method_name == "Cross-Correlation":
        return compare_cross_correlation(p1, p2)
    elif method_name == "Spaziatura Picchi":
        return compare_inter_peak_spacing(p1, p2)
    elif method_name == "Analisi FFT":
        return compare_fft_spectrum(p1, p2)
    elif method_name == "DTW Semplificato":
        return compare_dtw_approx(p1, p2)
    return 0.0, [], []


def analyze_trajectories_and_correlation_multimethod(img1, img2, r_min, r_max, method_name):
    radius_corrs = {}
    all_vals1, all_vals2 = [], []
    
    for r in range(r_min, r_max + 1):
        p1 = img1[r]
        p2 = img2[r]
        if np.max(p1) < 10 or np.max(p2) < 10:
            radius_corrs[r] = np.nan
            continue
            
        score, _, _ = evaluate_method(p1, p2, method_name)
        radius_corrs[r] = score
        
        # Per la correlazione globale se usiamo paired peaks
        if method_name == "Paired Peaks":
            pk1, pk2 = paired_peaks(p1, p2)
            if len(pk1) > 1 and len(pk2) > 1:
                all_vals1.append(img1[r, pk1])
                all_vals2.append(img2[r, pk2])
                
    if method_name == "Paired Peaks" and len(all_vals1) > 0:
        flat1 = np.concatenate(all_vals1)
        flat2 = np.concatenate(all_vals2)
        global_corr = np.corrcoef(flat1, flat2)[0, 1] if len(flat1) > 1 else 0.0
    else:
        # Media dei punteggi per raggio come metrica globale
        valid_scores = [s for s in radius_corrs.values() if not np.isnan(s)]
        global_corr = np.mean(valid_scores) if valid_scores else 0.0
        
    return global_corr, radius_corrs

def mix(img1, img2):
    h1, w1 = img1.shape[:2]
    h2, w2 = img2.shape[:2]
    center1 = (w1 // 2, h1 // 2)
    center2 = (w2 // 2, h2 // 2)
    maxRadius1 = np.sqrt(center1[0]**2 + center1[1]**2)
    maxRadius2 = np.sqrt(center2[0]**2 + center2[1]**2)

    polar_img1 = cv2.warpPolar(img1, (w1, int(maxRadius1)), center1, maxRadius1, 
                              cv2.WARP_FILL_OUTLIERS + cv2.WARP_POLAR_LINEAR)
    polar_img2 = cv2.warpPolar(img2, (w2, int(maxRadius2)), center2, maxRadius2, 
                              cv2.WARP_FILL_OUTLIERS + cv2.WARP_POLAR_LINEAR)
    polar_img1 = cv2.transpose(polar_img1) 
    polar_img2 = cv2.transpose(polar_img2)

    polar_img1_flipped = cv2.flip(polar_img1, 0)
    polar_img2_flipped = cv2.flip(polar_img2, 0)
    polar_img1_flipped = remove_high_contrast_noise(polar_img1_flipped)

    row_sums = np.sum(polar_img2_flipped, axis=1)
    valid_rows = np.where(row_sums > 64)[0]
    r_min = valid_rows[0] if len(valid_rows) > 0 else 0
    r_max = valid_rows[-1] if len(valid_rows) > 0 else polar_img2_flipped.shape[0] - 1

    # Metodo iniziale di default
    initial_method = "Paired Peaks"
    global_correlation, radius_corrs = analyze_trajectories_and_correlation_multimethod(
        polar_img1_flipped, polar_img2_flipped, r_min, r_max, initial_method
    )

    # --- CONFIGURAZIONE DELLA FIGURA CON GRIDSPEC E WIDGET RADIO ---
    fig = plt.figure(figsize=(16, 10))
    gs = gridspec.GridSpec(3, 4, height_ratios=[2.2, 2.2, 0.6], width_ratios=[1, 1, 0.7, 0.5], 
                           left=0.04, right=0.96, top=0.92, bottom=0.08, hspace=0.35, wspace=0.3)

    ax_img1 = fig.add_subplot(gs[0, 0])
    ax_img2 = fig.add_subplot(gs[0, 1])
    ax_img1.imshow(polar_img1_flipped, cmap='gray')
    ax_img1.set_title("Polar Img 1")
    ax_img2.imshow(polar_img2_flipped, cmap='gray')
    ax_img2.set_title("Polar Img 2")

    ax_sidebar = fig.add_subplot(gs[0:2, 2])
    radii = list(radius_corrs.keys())
    corrs = list(radius_corrs.values())
    line_sidebar, = ax_sidebar.plot(corrs, radii, color='purple', lw=1.5)
    ax_sidebar.axvline(0, color='gray', linestyle='--', alpha=0.5)
    ax_sidebar.set_title("Punteggio per Raggio")
    ax_sidebar.set_xlabel("Metric")
    ax_sidebar.set_ylabel("Raggio (r)")
    ax_sidebar.invert_yaxis()

    text_global = fig.text(0.65, 0.95, f"Metodo: {initial_method} | Globale: {global_correlation:.4f}", 
                           fontsize=10, fontweight='bold', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.6))

    ax_prof1 = fig.add_subplot(gs[1, 0])
    ax_prof2 = fig.add_subplot(gs[1, 1])

    initial_r = (r_min + r_max) // 2
    line1, = ax_prof1.plot(polar_img1_flipped[initial_r], color='blue')
    line2, = ax_prof2.plot(polar_img2_flipped[initial_r], color='orange')

    score_init, pk1_init, pk2_init = evaluate_method(polar_img1_flipped[initial_r], polar_img2_flipped[initial_r], initial_method)
    points1, = ax_prof1.plot(pk1_init, polar_img1_flipped[initial_r, pk1_init] if len(pk1_init)>0 else [], "o", color='darkblue')
    points2, = ax_prof2.plot(pk2_init, polar_img2_flipped[initial_r, pk2_init] if len(pk2_init)>0 else [], "o", color='orangered')

    ax_prof1.set_ylim(0, 255)
    ax_prof2.set_ylim(0, 255)
    ax_prof1.set_title(f"Profilo a raggio: {initial_r}")
    ax_prof2.set_title(f"Profilo a raggio: {initial_r}")

    text_r_corr = fig.text(0.04, 0.16, f"Punteggio al raggio {initial_r}: {score_init:.4f}", 
                           fontsize=11, fontweight='semibold', color='darkgreen')

    # Slider raggio
    ax_slider = fig.add_subplot(gs[2, 0:2])
    radius_slider = Slider(ax=ax_slider, label='Raggio (r)', valmin=r_min, valmax=r_max, valinit=initial_r, valfmt='%d')

    # RadioButtons per la selezione del metodo (posizionati nella colonna 3)
    ax_radio = fig.add_subplot(gs[0:2, 3])
    method_labels = ["Paired Peaks", "Cross-Correlation", "Spaziatura Picchi", "Analisi FFT", "DTW Semplificato"]
    radio_widget = RadioButtons(ax_radio, method_labels, active=0)

    # Stato corrente condiviso
    current_state = {"method": initial_method, "radius": initial_r, "corrs": radius_corrs}

    def update_all():
        r = current_state["radius"]
        m = current_state["method"]
        
        # ricalcola per il raggio corrente
        score, pk1, pk2 = evaluate_method(polar_img1_flipped[r], polar_img2_flipped[r], m)
        
        line1.set_ydata(polar_img1_flipped[r])
        line2.set_ydata(polar_img2_flipped[r])
        
        points1.set_xdata(pk1 if len(pk1)>0 else [])
        points1.set_ydata(polar_img1_flipped[r, pk1] if len(pk1)>0 else [])
        points2.set_xdata(pk2 if len(pk2)>0 else [])
        points2.set_ydata(polar_img2_flipped[r, pk2] if len(pk2)>0 else [])
        
        ax_prof1.set_title(f"Profilo a raggio: {r}")
        ax_prof2.set_title(f"Profilo a raggio: {r}")
        text_r_corr.set_text(f"Punteggio al raggio {r} ({m}): {score:.4f}")
        
        # Aggiorna sidebar plot
        corrs = list(current_state["corrs"].values())
        line_sidebar.set_ydata(list(current_state["corrs"].keys()))
        line_sidebar.set_xdata(corrs)
        ax_sidebar.relim()
        ax_sidebar.autoscale_view()
        ax_sidebar.axvline(0, color='gray', linestyle='--', alpha=0.5)
        
        fig.canvas.draw_idle()

    def on_slider_changed(val):
        current_state["radius"] = int(val)
        update_all()

    def on_radio_clicked(label):
        current_state["method"] = label
        g_corr, r_corrs = analyze_trajectories_and_correlation_multimethod(
            polar_img1_flipped, polar_img2_flipped, r_min, r_max, label
        )
        current_state["corrs"] = r_corrs
        text_global.set_text(f"Metodo: {label} | Globale: {g_corr:.4f}")
        update_all()

    radius_slider.on_changed(on_slider_changed)
    radio_widget.on_clicked(on_radio_clicked)

    plt.show()