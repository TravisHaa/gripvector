from gripvector import record_static_holds_raw_with_countdown, emg_mode

# -------- Main Program Loop -----------
if __name__ == '__main__':
    seconds_per_class = 3
    rest_seconds = 2
    file_name = str(seconds_per_class)+"_test_emg.csv"
    mode = emg_mode.RAW
    record_static_holds_raw_with_countdown(file_name, seconds_per_class, rest_seconds)
