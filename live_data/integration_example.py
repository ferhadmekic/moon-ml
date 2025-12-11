import asyncio
import pandas as pd
import os
import sys
import time
import traceback

from live_data.integration_replay_example import calculate_auction_data_ts

module_path = os.path.abspath(os.path.join('..'))
if module_path not in sys.path:
    sys.path.append(module_path)

from polygon_streamer_v03 import PolygonDataStreamer
from zmq_data_subscriber_async import ZMQDataSubscriberAsync
from logging_utils import build_logger

SERVER_ADDRESS =  "tcp://130.131.59.15:5016" #"tcp://127.0.0.1:5016"
MAX_MESSAGE_LENGTH = 1_000_000  # Adjust as needed
RECEIVE_TIMEOUT = 5  # Seconds, optional

def perform_inference(publisher, auction_df, live_data, hist_frame):
    # Placeholder for inference logic
    print(f"Performing inference: auction_df_len: {len(auction_df)}, live_data_len: {len(live_data)}, hist_frame_len: {len(hist_frame)}")
    sum_all_lengths = len(auction_df) + len(live_data) + len(hist_frame)
    result = {"inference_result": sum_all_lengths, "timestamp": time.time()}
    publisher.push_data(result)
    print(f"Published inference result: {result}")

async def main():
    logger = build_logger("../../logs", "inference_sample", log_level="INFO")
    zmq_subscriber = None
    from live_data.zmq_data_publisher import ZMQDataPublisher
    publisher = ZMQDataPublisher(
        allowed_ips_list=["130.131.59.15"],  # Change this to match your client IPs
        update_frequency=1,
        logger=logger,
        listening_url="tcp://0.0.0.0:5017",
        log_published_data=False,
        compress_data=False
    )

    polygon_streamer = None
    tickers = [
        "NVDA", "MSFT", "AAPL", "AMZN", "META", "AVGO", "GOOGL", "TSLA", "GOOG",
        "BRK B", "JPM", "V", "LLY", "NFLX", "XOM", "MA", "COST", "WMT", "ORCL",
        "JNJ", "PG", "HD", "ABBV", "PLTR", "BAC", "CVX", "PM", "GE", "CSCO",
        "KO", "IBM", "WFC", "UNH", "AMD", "CRM", "LIN", "DIS", "GS", "ABT",
        "INTU", "MCD", "RTX", "MRK", "NOW", "T", "TXN", "PEP", "CAT", "UBER",
        "ISRG", "BKNG", "VZ", "ACN", "QCOM", "MS", "C", "BA", "AXP", "SCHW",
        "SPGI", "BLK", "AMGN", "NEE", "ADBE", "AMAT", "GEV", "BSX", "TMO", "HON",
        "ETN", "PGR", "TJX", "COF", "PFE", "UNP", "GILD", "SYK", "PANW", "CMCSA",
        "LRCX", "MU", "DE", "APH", "KLAC", "LOW", "ADP", "BX", "CRWD", "DHR",
        "ADI", "VRTX", "MDT", "ANET", "COP", "TMUS", "SNPS", "AMT", "SBUX", "SO",
        "ICE", "MMC", "CB", "INTC", "PLD", "CEG", "WELL", "MO", "CME", "TT",
        "KKR", "LMT", "BMY", "DUK", "FI", "PH", "MDLZ", "MCK", "TDG", "COIN",
        "NKE", "RCL", "CDNS", "WM", "DASH", "MMM", "ORLY", "EMR", "AJG", "CI",
        "SHW", "PNC", "MCO", "EQIX", "CVS", "CTAS", "AON", "HWM", "GD", "PYPL",
        "UPS", "USB", "JCI", "CMG", "WMB", "BK", "MSI", "CL", "NOC", "FTNT",
        "ITW", "ECL", "APO", "NEM", "ZTS", "APD", "FCX", "CSX", "HLT", "VST",
        "EOG", "ADSK", "HCA", "ELV", "NSC", "AZO", "MAR", "CARR", "TRV", "ABNB",
        "ROP", "PWR", "TFC", "AEP", "NXPI", "REGN", "DLR", "AXON", "MPC"
    ]
    tickers = [
        "NVDA", "MSFT", "AAPL", "AMZN", "META", "AVGO", "GOOGL", "TSLA", "GOOG",
        "BRK B", "JPM", "V", "LLY", "NFLX", "XOM", "MA", "COST", "WMT", "ORCL",
        "JNJ", "PG", "HD", "ABBV", "PLTR", "BAC", "CVX", "PM", "GE", "CSCO",
        "KO", "IBM", "WFC", "UNH", "AMD", "CRM", "LIN", "DIS", "GS", "ABT",
    ]

    try:
        zmq_subscriber = None
        polygon_streamer = PolygonDataStreamer(
            api_key="eF7CD5HgjMk8ONb5LCW7ysnpa9htPkIA",
            tickers=tickers,
            output_file="live_data.csv"
        )
        polygon_streamer.initialize()
        polygon_streamer.start()

        loop_count = 0
        while True:
            try:
                loop_count += 1
                if not polygon_streamer.is_ready():
                    await asyncio.sleep(1.0)
                    if loop_count % 30 == 0:
                        current_dt = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
                        print(f"{current_dt} Waiting for PolygonDataStreamer to be ready...")
                    continue

                if zmq_subscriber is None:
                    zmq_subscriber = ZMQDataSubscriberAsync(
                        logger=logger,
                        address=SERVER_ADDRESS,
                        max_len=MAX_MESSAGE_LENGTH,
                        recv_timeout=RECEIVE_TIMEOUT,
                        data_is_compressed=True
                    )
                    await asyncio.sleep(1.0)

                if zmq_subscriber.is_empty():
                    await asyncio.sleep(0.3)
                    if loop_count % 30 == 0:
                        current_dt = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
                        print(f"{current_dt} Waiting for data...")
                    continue

                received_data = await zmq_subscriber.get_data()
                if received_data is None:
                    continue

                current_dt_str = received_data['current_dt']
                auction_data_ts = calculate_auction_data_ts(current_dt_str)
                auction_data = received_data['auction_data']
                if auction_data is not None:
                    auction_df = pd.DataFrame.from_dict(auction_data, orient='index').reset_index(drop=True)
                    hist_frame, live_data = await polygon_streamer.get_frame()
                    if hist_frame is None or live_data is None:
                        #print("Historical or live data is None, skipping inference.")
                        continue
                    print(f"Received auction data length: {len(auction_df)}; live data length: {len(live_data)}; hist data length: {len(hist_frame)}")
                    perform_inference(publisher, auction_df, live_data, hist_frame)
            except asyncio.CancelledError:
                break
            except KeyboardInterrupt:
                print("KeyboardInterrupt received. Exiting...")
                break
    except Exception as e:
        print(f"An error occurred: {e}")
        exception_stack_trace = traceback.format_exc()
        print(f"Stack trace: {exception_stack_trace}")
    finally:
        if polygon_streamer:
            polygon_streamer.stop()
        else:
            print("PolygonDataStreamer was not initialized.")

        if zmq_subscriber:
            await zmq_subscriber.close()
            print("ZMQDataSubscriberAsync closed.")
        else:
            print("ZMQDataSubscriberAsync was not initialized.")

        if polygon_streamer:
            await polygon_streamer.check_graceful_close()

if __name__ == "__main__":
    asyncio.run(main())
