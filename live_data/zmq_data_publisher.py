import asyncio
import traceback
import datetime as dtm
import msgpack
import zstandard as zstd
import zmq
import zmq.auth
from zmq.auth.thread import ThreadAuthenticator
import os
import time
import threading
from queue import Queue

from logging_utils import build_logger

SERVER_PUBLIC_KEY_FILE = "server_public.key"
SERVER_SECRET_KEY_FILE = "server_secret.key"

class ZMQDataPublisher:
    def __init__(self, allowed_ips_list, update_frequency, logger, listening_url="tcp://0.0.0.0:5017",
                 log_published_data=False, compress_data=False, server_public_key_file=SERVER_PUBLIC_KEY_FILE,
                 server_secret_key_file=SERVER_SECRET_KEY_FILE):
        self._update_frequency = update_frequency
        self._last_update_time = time.time()
        self._last_update_time_per_category = {}
        self._listening_url = listening_url
        self._logger = logger
        self._log_published_data = log_published_data
        self._compress_data = compress_data

        """
        Initializes the DataPublisher by setting up ZeroMQ context, authenticator,
        loading or generating CURVE keypair, and starting the publisher thread.
        """
        self.context = zmq.Context()
        self.authenticator = ThreadAuthenticator(self.context)
        self.authenticator.start()

        # Allow specific IPs
        for aip in allowed_ips_list:
            self.authenticator.allow(aip)

        # Configure CURVE authentication to allow any authenticated client from allowed domains
        self.authenticator.configure_curve(domain="*", location=zmq.auth.CURVE_ALLOW_ANY)

        # Load or generate server CURVE keypair
        if os.path.exists(server_public_key_file) and os.path.exists(server_secret_key_file):
            with open(server_public_key_file, "r") as f:
                self.server_public = f.read().strip().encode()
            with open(server_secret_key_file, "r") as f:
                self.server_secret = f.read().strip().encode()
            self._logger.info("ZMQDataPublisher[{self._listening_url}]: Loaded existing CURVE keypair.")
            print(f"ZMQDataPublisher[{self._listening_url}]: Loaded public key: {self.server_public.decode()}")
        else:
            self.server_public, self.server_secret = zmq.curve_keypair()
            with open(server_public_key_file, "w") as f:
                f.write(self.server_public.decode())
            with open(server_secret_key_file, "w") as f:
                f.write(self.server_secret.decode())
            self._logger.info("ZMQDataPublisher[{self._listening_url}]: Generated new CURVE keypair and saved to files.")
            print(f"ZMQDataPublisher[{self._listening_url}]: Generated public key: {self.server_public.decode()}")

        # Initialize a thread-safe queue for incoming data to be published
        self.queue = Queue()

        # Start the publisher thread
        self.publish_thread = threading.Thread(target=self._publish)
        #self.publish_thread.daemon = True  # Daemonize thread to exit with the main program
        self.publish_thread.start()

    def _publish(self):
        """
        Publisher thread that sets up the PUB socket and continuously listens for
        data to publish from the queue.
        """
        # Setup PUB socket with CURVE security
        pub_socket = self.context.socket(zmq.PUB)
        pub_socket.curve_secretkey = self.server_secret
        pub_socket.curve_publickey = self.server_public
        pub_socket.curve_server = True
        pub_socket.bind(self._listening_url)
        self._logger.info(f"PUB socket bound to {self._listening_url}")

        while True:
            try:
                # Wait for new data to publish
                data = self.queue.get()  # This call blocks until data is available
                if data is None:
                    # None is a sentinel value to terminate the thread
                    self._logger.info("Publisher thread received shutdown signal.")
                    break
                if self._compress_data:
                    packed = msgpack.packb(data)
                    compressed = zstd.ZstdCompressor(level=3).compress(packed)
                    pub_socket.send(compressed)
                else:
                    pub_socket.send_json(data)
                    print(f"Data published: {data}")
                if self._log_published_data:
                    self._logger.debug(f"ZMQDataPublisher[{self._listening_url}]: data published {data=}")
            except Exception as e:
                self._logger.info(f"ZMQDataPublisher[{self._listening_url}]: An error occurred in the publisher thread: {e}")
                # log stacktrace
                self._logger.info(f"ZMQDataPublisher[{self._listening_url}]: An error occurred in the publisher thread: {traceback.format_exc()}")

        # Clean up the PUB socket
        pub_socket.close()
        print("PUB socket closed.")

    def push_data(self, data):
        current_time = time.time()
        if current_time - self._last_update_time > self._update_frequency:
            self.queue.put(data)
            self._last_update_time = current_time
            return True
        return False

    def push_category_data(self, data, category: str, current_dt: dtm.datetime = None):
        current_time = time.time()
        if current_dt is not None:
            current_time = current_dt.timestamp()

        if category not in self._last_update_time_per_category or current_time - self._last_update_time_per_category[category] > self._update_frequency:
            self.queue.put(data)
            self._last_update_time_per_category[category] = current_time
            return True
        return False

    def close(self):
        """
        Cleans up resources by signaling the publisher thread to terminate and
        stopping the authenticator.
        """
        self._logger.info(f"ZMQDataPublisher[{self._listening_url}]: Shutting down the DataPublisher...")
        self.queue.put(None)  # Send sentinel value to terminate the publisher thread
        self.publish_thread.join()
        self._logger.info("Thread has joined")
        self.authenticator.stop()
        self._logger.info("ZMQ authenticator has stopped")
        time.sleep(1)
        self.context.term()
        self._logger.info("ZMQ context has been terminated")


async def main():
    logger = build_logger("../../logs", "zmq_data_publisher", log_level="DEBUG")
    publisher = ZMQDataPublisher(
        allowed_ips_list=["130.131.59.15"],  # Change this to match your client IPs
        update_frequency=1,
        logger=logger,
        listening_url="tcp://0.0.0.0:5017",
        log_published_data=False,
        compress_data=False
    )

    loop_count = 0
    while True:
        try:
            loop_count += 1
            await asyncio.sleep(1)
            print(f"Publishing data... {loop_count}")
            data = {"timestamp": time.time(), "value": loop_count}
            publisher.push_data(data)
        except asyncio.CancelledError:
            break
        except KeyboardInterrupt:
            print("KeyboardInterrupt received. Exiting...")
            break
        except Exception as e:
            print(f"An error occurred: {e}")
            break

    publisher.close()
    await asyncio.sleep(3)
    print("ZMQDataPublisher closed.")

if __name__ == "__main__":
    asyncio.run(main())

