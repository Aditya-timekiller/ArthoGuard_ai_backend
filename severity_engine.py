def calculate_therapy_mode(pain_score, swelling_score, stiffness_score):
    # 1. Apply the weights we designed
    pain_weight = 0.40
    swelling_weight = 0.35
    stiffness_weight = 0.25
    
    # 2. Calculate the final Severity Score
    severity_score = (pain_score * pain_weight) + \
                     (swelling_score * swelling_weight) + \
                     (stiffness_score * stiffness_weight)
    
    # 3. Map the score to the ESP32 Hardware Modes
    hardware_mode = ""
    if severity_score <= 33:
        hardware_mode = "o-mode"
    elif severity_score <= 66:
        hardware_mode = "r-mode"
    else:
        hardware_mode = "j-mode"
        
    return severity_score, hardware_mode

# --- Testing the Engine ---
# Let's input our test patient: 80 Pain, 70 Swelling, 50 Stiffness
final_score, mode = calculate_therapy_mode(80, 70, 50)

print(f"Patient Severity Score: {final_score}")
print(f"Hardware Signal to send to ESP32: {mode}")