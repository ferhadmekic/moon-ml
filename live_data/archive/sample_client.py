import time
import traceback

from live_data.zmq_data_subscriber import ZMQDataSubscriber

SERVER_ADDRESS = "tcp://127.0.0.1:5016"

if __name__ == "__main__":
    zmq_subscriber = None
    try:
        zmq_subscriber = ZMQDataSubscriber(None, address=SERVER_ADDRESS, data_is_compressed=True)

        loop_count = 0
        while True:
            try:
                loop_count += 1
                if zmq_subscriber.is_empty():
                    time.sleep(0.3)
                    if loop_count % 30 == 0:
                        current_dt = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
                        print(f"{current_dt} Waiting for data...")
                    continue

                auction_data = zmq_subscriber.get_data()
                if auction_data is not None:
                    print(f"Received auction data: {auction_data}")
                else:
                    print("No data received yet.")
            except KeyboardInterrupt:
                print("KeyboardInterrupt received. Exiting...")
                break
    except Exception as e:
        print(f"An error occurred: {e}")
        # log stack trace
        exception_stack_trace = traceback.format_exc()
        print(f"stack trace: {exception_stack_trace}")
    finally:
        if zmq_subscriber:
            zmq_subscriber.close()
            print("ZMQDataSubscriber closed.")
        else:
            print("ZMQDataSubscriber was not initialized.")