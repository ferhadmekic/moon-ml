import asyncio
import time
import traceback

from live_data.zmq_data_subscriber_async import ZMQDataSubscriberAsync

SERVER_ADDRESS = "tcp://127.0.0.1:5016"
MAX_MESSAGE_LENGTH = 1_000_000  # Adjust as needed
RECEIVE_TIMEOUT = 5  # Seconds, optional

async def main():
    zmq_subscriber = None
    try:
        zmq_subscriber = ZMQDataSubscriberAsync(
            logger=None,
            address=SERVER_ADDRESS,
            max_len=MAX_MESSAGE_LENGTH,
            recv_timeout=RECEIVE_TIMEOUT,
            data_is_compressed=True
        )

        loop_count = 0
        while True:
            try:
                loop_count += 1
                if zmq_subscriber.is_empty():
                    await asyncio.sleep(0.3)
                    if loop_count % 30 == 0:
                        current_dt = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
                        print(f"{current_dt} Waiting for data...")
                    continue

                auction_data = await zmq_subscriber.get_data()
                if auction_data:
                    print(f"Received auction data: {auction_data}")
                else:
                    print("No data received yet.")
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
        if zmq_subscriber:
            await zmq_subscriber.close()
            print("ZMQDataSubscriberAsync closed.")
        else:
            print("ZMQDataSubscriberAsync was not initialized.")

if __name__ == "__main__":
    asyncio.run(main())
