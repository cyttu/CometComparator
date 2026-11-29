import cv2
from matplotlib import pyplot as plt
import numpy as np
from scipy.signal import find_peaks
from matplotlib.widgets import Slider
import matplotlib.gridspec as gridspec

def remove_high_contrast_noise(img, kernel_size=25, 
                               y_start=0, threshold_start=1.0, 
                               y_end=None, threshold_end=20.0):
    """
    Rimuove le tracce ad alto contrasto (stelle nel background) 
    con soglie fisse prima di y_start e dopo y_end,
    e una transizione lineare nell'intervallo tra y_start e y_end.
    """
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
    """
    Trova picchi nel profilo di luminosità del modello e della fotografia.
    """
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

def analyze_trajectories_and_correlation(img1, img2, r_min, r_max):
    """
    Traccia i picchi per ogni raggio, calcola la correlazione globale 
    e memorizza la correlazione per ciascun raggio, filtrando i dati piatti.
    """
    all_peaks_img1 = []
    all_peaks_img2 = []
    radius_corrs = {}
    
    for r in range(r_min, r_max + 1):
        p1 = img1[r]
        p2 = img2[r]
        
        # Salta i raggi in cui il segnale è troppo debole in una delle due immagini
        if np.max(p1) < 10 or np.max(p2) < 10:
            radius_corrs[r] = np.nan
            continue
            
        pk1, pk2 = paired_peaks(p1, p2)
        
        if len(pk1) > 1 and len(pk2) > 1:
            vals1 = img1[r, pk1]
            vals2 = img2[r, pk2]
            
            # Verifica che ci sia varianza per evitare NaN o divisioni per zero
            if np.std(vals1) > 1e-5 and np.std(vals2) > 1e-5:
                all_peaks_img1.append(vals1)
                all_peaks_img2.append(vals2)
                r_corr = np.corrcoef(vals1, vals2)[0, 1]
                radius_corrs[r] = r_corr if not np.isnan(r_corr) else 0.0
            else:
                radius_corrs[r] = 0.0
        else:
            radius_corrs[r] = 0.0
            
    # Correlazione globale filtrando i NaN
    if len(all_peaks_img1) > 0:
        flat_p1 = np.concatenate(all_peaks_img1)
        flat_p2 = np.concatenate(all_peaks_img2)
        
        if len(flat_p1) > 1 and len(flat_p2) > 1:
            global_corr = np.corrcoef(flat_p1, flat_p2)[0, 1]
        else:
            global_corr = 0.0
    else:
        global_corr = 0.0
        
    return global_corr, radius_corrs

def mix(img1, img2):
    # Coordinate polari
    h1, w1 = img1.shape[:2]
    h2, w2 = img2.shape[:2]
    center1 = (w1 // 2, h1 // 2)
    center2 = (w2 // 2, h2 // 2)
    maxRadius1 = np.sqrt(center1[0]**2 + center1[1]**2)
    maxRadius2 = np.sqrt(center2[0]**2 + center2[1]**2)

    dsize1 = (w1, int(maxRadius1))
    dsize2 = (w2, int(maxRadius2))

    polar_img1 = cv2.warpPolar(img1, dsize1, center1, maxRadius1, 
                          cv2.WARP_FILL_OUTLIERS + cv2.WARP_POLAR_LINEAR)
    polar_img2 = cv2.warpPolar(img2, dsize2, center2, maxRadius2, 
                          cv2.WARP_FILL_OUTLIERS + cv2.WARP_POLAR_LINEAR)
    polar_img1 = cv2.transpose(polar_img1) 
    polar_img2 = cv2.transpose(polar_img2)

    polar_img1_flipped = cv2.flip(polar_img1, 0)
    polar_img2_flipped = cv2.flip(polar_img2, 0)
    
    polar_img1_flipped = remove_high_contrast_noise(polar_img1_flipped)

    # Ricerca limiti dell'oggetto
    row_sums = np.sum(polar_img2_flipped, axis=1)
    threshold = 64 
    valid_rows = np.where(row_sums > threshold)[0]

    if len(valid_rows) > 0:
        r_min = valid_rows[0]   
        r_max = valid_rows[-1]  
    else:
        r_min = 0
        r_max = polar_img2_flipped.shape[0] - 1

    print(f"Oggetto rilevato da raggio {r_min} a raggio {r_max}")

    # --- CALCOLO CORRELAZIONE GLOBALE E PER RAGGIO ---
    global_correlation, radius_corrs = analyze_trajectories_and_correlation(
        polar_img1_flipped, polar_img2_flipped, r_min, r_max
    )
    print(f"Correlazione globale lungo l'intero percorso: {global_correlation:.4f}")

    # --- CONFIGURAZIONE DELLA FIGURA CON GRIDSPEC ---
    fig = plt.figure(figsize=(15, 10))
    gs = gridspec.GridSpec(3, 3, height_ratios=[2.2, 2.2, 0.6], width_ratios=[1, 1, 0.7], 
                           left=0.06, right=0.95, top=0.92, bottom=0.08, hspace=0.35, wspace=0.3)

    # 1. Immagini polari in alto (colonne 0 e 1, riga 0)
    ax_img1 = fig.add_subplot(gs[0, 0])
    ax_img2 = fig.add_subplot(gs[0, 1])

    ax_img1.imshow(polar_img1_flipped, cmap='gray')
    ax_img1.set_title("Polar Img 1")
    ax_img2.imshow(polar_img2_flipped, cmap='gray')
    ax_img2.set_title("Polar Img 2")

    # Evidenziazione limiti sulle immagini polari
    for ax in [ax_img1, ax_img2]:
        ax.axhline(r_min, color='red', linestyle='--', linewidth=1.2, alpha=0.8, label=f'Limiti ({r_min}-{r_max})')
        ax.axhline(r_max, color='red', linestyle='--', linewidth=1.2, alpha=0.8)
        ax.legend(loc='upper right', fontsize=8)

    # 2. Pannello laterale a destra (colonna 2, righe 0 e 1) per il grafico della correlazione per raggio
    ax_sidebar = fig.add_subplot(gs[0:2, 2])
    radii = list(radius_corrs.keys())
    corrs = list(radius_corrs.values())
    ax_sidebar.plot(corrs, radii, color='purple', lw=1.5)
    ax_sidebar.axvline(0, color='gray', linestyle='--', alpha=0.5)
    
    # Evidenziazione limiti sul grafico laterale
    ax_sidebar.axhline(r_min, color='red', linestyle='--', alpha=0.7, label=f'r_min: {r_min}')
    ax_sidebar.axhline(r_max, color='red', linestyle='--', alpha=0.7, label=f'r_max: {r_max}')
    ax_sidebar.legend(loc='lower left', fontsize=9)

    ax_sidebar.set_title("Correlazione per Raggio")
    ax_sidebar.set_xlabel("Coefficiente")
    ax_sidebar.set_ylabel("Raggio (r)")
    ax_sidebar.invert_yaxis() # Inverte per allinearsi con l'asse verticale delle immagini

    # Box con la correlazione globale in alto a destra
    fig.text(0.72, 0.95, f"Correlazione Globale: {global_correlation:.4f}", 
             fontsize=11, fontweight='bold', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.6))

    # 3. Profili di luminosità (colonne 0 e 1, riga 1)
    ax_prof1 = fig.add_subplot(gs[1, 0])
    ax_prof2 = fig.add_subplot(gs[1, 1])

    initial_r = (r_min + r_max) // 2

    line1, = ax_prof1.plot(polar_img1_flipped[initial_r], color='blue')
    line2, = ax_prof2.plot(polar_img2_flipped[initial_r], color='orange')

    img1_peaks, img2_peaks = paired_peaks(polar_img1_flipped[initial_r], polar_img2_flipped[initial_r])
    points1, = ax_prof1.plot(img1_peaks, polar_img1_flipped[initial_r, img1_peaks], "o", color='darkblue')
    points2, = ax_prof2.plot(img2_peaks, polar_img2_flipped[initial_r, img2_peaks], "o", color='orangered')

    ax_prof1.set_ylim(0, 255)
    ax_prof2.set_ylim(0, 255)
    ax_prof1.set_title(f"Profilo a raggio: {initial_r}")
    ax_prof2.set_title(f"Profilo a raggio: {initial_r}")

    # 4. Testo dinamico sopra lo slider con la correlazione del raggio specifico
    initial_r_corr = radius_corrs.get(initial_r, 0.0)
    text_r_corr = fig.text(0.06, 0.16, f"Correlazione al raggio {initial_r}: {initial_r_corr:.4f}", 
                           fontsize=11, fontweight='semibold', color='darkgreen')

    # 5. Slider in basso (riga 2, colonne 0 e 1)
    ax_slider = fig.add_subplot(gs[2, 0:2])
    radius_slider = Slider(
        ax=ax_slider,
        label='Raggio (r)',
        valmin=r_min,        
        valmax=r_max,        
        valinit=initial_r,
        valfmt='%d'
    )

    def update(val):
        r = int(radius_slider.val)
        line1.set_ydata(polar_img1_flipped[r])
        line2.set_ydata(polar_img2_flipped[r])

        img1_peaks, img2_peaks = paired_peaks(polar_img1_flipped[r], polar_img2_flipped[r])
        points1.set_xdata(img1_peaks)
        points1.set_ydata(polar_img1_flipped[r, img1_peaks])
        points2.set_xdata(img2_peaks)
        points2.set_ydata(polar_img2_flipped[r, img2_peaks])
        
        ax_prof1.set_title(f"Profilo a raggio: {r}")
        ax_prof2.set_title(f"Profilo a raggio: {r}")
        
        # Aggiorna il testo sopra lo slider con la correlazione del raggio corrente
        current_corr = radius_corrs.get(r, 0.0)
        text_r_corr.set_text(f"Correlazione al raggio {r}: {current_corr:.4f}")
        
        fig.canvas.draw_idle()

    radius_slider.on_changed(update)
    plt.show()