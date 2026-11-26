import cv2
from matplotlib import pyplot as plt
import numpy as np
from scipy.signal import find_peaks
from matplotlib.widgets import Slider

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

    #media locale e la deviazione standard (contrasto locale)
    mean = cv2.blur(img, (kernel_size, kernel_size))
    mean_sq = cv2.blur(img**2, (kernel_size, kernel_size))
    local_std = np.sqrt(np.maximum(mean_sq - mean**2, 0))
    
    #profilo delle soglie riga per riga
    threshold_profile = np.empty(h, dtype=np.float32)
    
    #prima di y_start: valore fisso di partenza
    threshold_profile[:y_start] = threshold_start
    
    #tra y_start e y_end: transizione graduale
    if y_end > y_start:
        ramp_len = y_end - y_start + 1
        threshold_profile[y_start:y_end+1] = np.linspace(threshold_start, threshold_end, ramp_len)
    else:
        threshold_profile[y_start] = threshold_start
        
    #dopo y_end: valore fisso finale
    threshold_profile[y_end+1:] = threshold_end
    
    #espande la soglia alla dimensione della larghezza (h, 1) -> (h, w)
    threshold_matrix = threshold_profile[:, np.newaxis]
    
    #maschera basata sulla soglia dinamica dipendente da y
    mask = local_std > threshold_matrix
    
    #gestione opzionale del fade verticale
    y_ramp = np.linspace(0, 1, h)[:, np.newaxis]
    weight = 1.0 - y_ramp
    
    effective_mask = mask.astype(np.float32) * weight
    #sostituzione delle zone ad alto contrasto
    cleaned = img * (1.0 - effective_mask) + mean * effective_mask
    
    return np.clip(cleaned, 0, 255).astype(np.uint8)

def paired_peaks(photo_profile, model_profile):
    """
    Trova picchi nel profilo di luminosità del modello (una riga dell'immagine in trasf. polare)
    e tenta di trovare picchi corrispondenti (pos. orizzontale simile) nel profilo della fotografia.
    Ritorna le posizioni dei picchi trovati in entrambi i profili.
    
    Un picco nella fotografia viene cercato solo se è presente uno corrispondente nel modello
    perché il modello potrebbe non contenere la coda della cometa che deve quindi essere
    ignorata nella fotografia
    """

    model_peaks, _ = find_peaks(model_profile,
                             prominence=(np.max(model_profile) - np.min(model_profile)) // 4,
                             )

    # per ogni picco nel modello cerca un picco nella foto distante al massimo `find_dist`
    find_dist = photo_profile.shape[0] // 20
    photo_peaks = np.zeros_like(model_peaks)
    for i, peak_pos in enumerate(model_peaks):
        left = peak_pos - find_dist if peak_pos - find_dist > 0 else 0
        right = peak_pos + find_dist if peak_pos + find_dist < photo_profile.shape[0] else photo_profile.shape[0]
        search_window = photo_profile[left:right]
        found, _ = find_peaks(search_window,
                              #prominence=(np.max(search_window) - np.min(search_window)) // 4,
                              )
        
        found += left # posizioni rispetto a search_window diventano rispetto a photo_profile
        # trova il più vicino a peak_pos
        min_dist = photo_profile.shape[0]
        closest = left
        for found_pos in found:
            d = abs(found_pos - peak_pos)
            if d < min_dist:
                min_dist = d
                closest = found_pos
        
        photo_peaks[i] = closest

    return photo_peaks, model_peaks

def mix(img1, img2):
        
        #coordinate polari
        h1, w1 = img1.shape[:2]
        h2, w2 = img2.shape[:2]
        center1= (w1 // 2, h1 // 2)
        center2= (w2 // 2, h2 // 2)
        maxRadius1 = np.sqrt(center1[0]**2 + center1[1]**2)
        maxRadius2 = np.sqrt(center2[0]**2 + center2[1]**2)

        dsize1 = (w1, int(maxRadius1))
        dsize2 = (w2, int(maxRadius2))

        polar_img1 = cv2.warpPolar(img1, dsize1, center1, maxRadius1, 
                              cv2.WARP_FILL_OUTLIERS + cv2.WARP_POLAR_LINEAR)
        polar_img2 = cv2.warpPolar(img2, dsize2, center2, maxRadius2, 
                              cv2.WARP_FILL_OUTLIERS + cv2.WARP_POLAR_LINEAR)
        polar_img1 = cv2.transpose(polar_img1) # centro dell'immagine originale corrisponde alla prima riga
        polar_img2 = cv2.transpose(polar_img2)

        # per visualizzazione: centro corrisponde all'ultima riga, che appare in basso
        polar_img1_flipped = cv2.flip(polar_img1, 0)
        polar_img2_flipped = cv2.flip(polar_img2, 0)
        
        # pulisce solo fotografia
        polar_img1_flipped = remove_high_contrast_noise(polar_img1_flipped)

        # --- RICERCA CORRETTA DEI LIMITI DELL'OGGETTO ---
        # Sommiamo l'intensità lungo le righe per trovare dove c'è segnale (> threshold)
        row_sums = np.sum(polar_img2_flipped, axis=1)
        threshold = 64 

        # Trova tutti gli indici delle righe che superano la soglia
        valid_rows = np.where(row_sums > threshold)[0]

        if len(valid_rows) > 0:
            r_min = valid_rows[0]   # Il primo punto in alto dove inizia l'oggetto
            r_max = valid_rows[-1]  # L'ultimo punto in basso ("terra") prima del bordo
        else:
            r_min = 0
            r_max = polar_img2_flipped.shape[0] - 1

        print(f"Oggetto rilevato da raggio {r_min} a raggio {r_max}")

        # Unica configurazione della figura con le immagini in alto e lo slider in basso
        fig, ax = plt.subplots(2, 2, figsize=(10, 8))
        plt.subplots_adjust(bottom=0.25)

        ax[0, 0].imshow(polar_img1_flipped, cmap='gray')
        ax[0, 0].set_title("Polar Img 1")
        ax[0, 1].imshow(polar_img2_flipped, cmap='gray')
        ax[0, 1].set_title("Polar Img 2")

        # Partiamo da una posizione iniziale a metà tra inizio e fine oggetto
        initial_r = (r_min + r_max) // 2

        line1, = ax[1, 0].plot(polar_img1_flipped[initial_r], color='blue')
        line2, = ax[1, 1].plot(polar_img2_flipped[initial_r], color='orange')

        img1_peaks, img2_peaks = paired_peaks(polar_img1_flipped[initial_r], polar_img2_flipped[initial_r])
        points1, = ax[1, 0].plot(img1_peaks, polar_img1_flipped[initial_r, img1_peaks], "o")
        points2, = ax[1, 1].plot(img2_peaks, polar_img2_flipped[initial_r, img2_peaks], "o")

        ax[1, 0].set_ylim(0, 255)
        ax[1, 1].set_ylim(0, 255)
        
        ax[1, 0].set_title(f"Profilo a raggio: {initial_r}")
        ax[1, 1].set_title(f"Profilo a raggio: {initial_r}")

        # --- SLIDER CON LIMITI CORRETTI (da r_min a r_max) ---
        ax_slider = plt.axes([0.25, 0.1, 0.5, 0.03])
        radius_slider = Slider(
            ax=ax_slider,
            label='Raggio (r)',
            valmin=r_min,        # Inizio dell'oggetto (salta il nero in alto)
            valmax=r_max,        # Fine dell'oggetto ("terra")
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
            ax[1, 0].set_title(f"Profilo a raggio: {r}")
            ax[1, 1].set_title(f"Profilo a raggio: {r}")
            fig.canvas.draw_idle()

        radius_slider.on_changed(update)
        plt.show()
        
        #TO DO:
        #find traiettorie
        #allinea al meglio due immagini
        #correlazione
        return