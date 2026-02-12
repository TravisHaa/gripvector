import argparse

from gripvector import record_static_holds_raw_with_countdown

parser = argparse.ArgumentParser()
parser.add_argument("csv", help="where to save the csv file")
parser.add_argument(
    "-l",
    "--seconds_per_class",
    help="number of seconds to record for each class",
    type=int,
    default=5,
)
parser.add_argument(
    "-r",
    "--rest_seconds",
    help="number of seconds to rest between each class",
    type=int,
    default=2,
)
args = parser.parse_args()

# -------- Main Program Loop -----------
if __name__ == "__main__":
    record_static_holds_raw_with_countdown(
        args.csv, args.seconds_per_class, args.rest_seconds
    )
