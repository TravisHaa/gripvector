import multiprocessing
from gripvector import record_labeled_dataset, emg_mode

# -------- Main Program Loop -----------
if __name__ == '__main__':
    seconds_per_class = 3
    rest_seconds = 2
    file_name = str(seconds_per_class)+"_test_emg.csv"
    mode = emg_mode.PREPROCESSED
    p = multiprocessing.Process(target=record_labeled_dataset, args=(mode, file_name, seconds_per_class, rest_seconds))
    p.start()
