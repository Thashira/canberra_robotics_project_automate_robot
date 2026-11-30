from robotics.data.pipeline import run_pipeline
import argparse

def main():
    parser = argparse.ArgumentParser(description="Run the data collection pipeline")
    parser.add_argument("--capture_interval",type=int,default=4)
    parser.add_argument("--height",type=int,default=128)
    parser.add_argument("--width",type=int,default=128)
    args = parser.parse_args()

    run_pipeline(capture_interval=args.capture_interval,height=args.height,width=args.width)

if __name__ == "__main__":
    main()
