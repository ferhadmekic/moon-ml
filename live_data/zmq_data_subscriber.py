import sys
import threading
import traceback

import msgpack
import zstandard as zstd
import zmq
from queue import Queue

SERVER_PUBLIC_KEY_FILE = "server_public.key"

class ZMQDataSubscriber:
    def __init__(self, logger, address="tcp://127.0.0.1:5001", pk_file_path=SERVER_PUBLIC_KEY_FILE,
                 data_is_compressed=False):
        self._data_is_compressed = data_is_compressed
        """
        Initializes the DataSubscriber by setting up ZeroMQ context, loading the server's
        public key, generating the client CURVE keypair, and starting the subscriber thread.
        """
        self._logger = logger
        self.context = zmq.Context()

        # Load server public key
        try:
            with open(pk_file_path, "r") as f:
                self.server_public = f.read().strip().encode()
        except FileNotFoundError:
            print(f"Error: {pk_file_path=} not found. Ensure the publisher has generated it.")
            sys.exit(1)

        # Generate client CURVE keypair
        self.client_public, self.client_secret = zmq.curve_keypair()
        self._log_info("Generated new CURVE keypair.")

        # Queue to hold received data
        self.queue = Queue()

        # Start the subscriber thread
        self.sub_thread = threading.Thread(target=self._subscribe, args=(address,))
        self.sub_thread.daemon = True  # Daemonize thread to exit with the main program
        self.sub_thread.start()

        self._log_info("Subscriber started.")
        print("Subscriber started.")
        print(f"Your public key: {self.client_public.decode()}")

    def _subscribe(self, address):
        """
        Thread that sets up the SUB socket with CURVE security and listens for incoming messages.
        Received messages are pushed to the queue.
        """
        # Setup SUB socket with CURVE security
        sub_socket = self.context.socket(zmq.SUB)
        sub_socket.curve_publickey = self.client_public
        sub_socket.curve_secretkey = self.client_secret
        sub_socket.curve_serverkey = self.server_public
        sub_socket.connect(address)
        sub_socket.setsockopt_string(zmq.SUBSCRIBE, "")
        self._log_info(f"Subscriber connected to {address}.")

        try:
            while True:
                if self._data_is_compressed:
                    compressed = sub_socket.recv()
                    decompressed = zstd.ZstdDecompressor().decompress(compressed)
                    recv_data = msgpack.unpackb(decompressed, strict_map_key=False)
                else:
                    recv_data = sub_socket.recv_json()
                self.queue.put(recv_data)

        except Exception as e:
            print(f"An error occurred in the subscriber thread: {e}")
            self._log_error(f"An error occurred in the subscriber thread: {e}")
            # lock stack trace
            exception_stack_trace = traceback.format_exc()
            self._log_error(f"Subscriber stack trace: {exception_stack_trace}")
        finally:
            sub_socket.close()
            print("SUB socket closed.")
            self._log_info("Subscriber socket closed.")

    def get_data(self):
        """
        Retrieves data from the queue. This method is non-blocking.

        :return: Received data from the queue if available, otherwise None.
        """
        return self.queue.get()

    def is_empty(self):
        #print(f"Checking queue {self.queue.qsize()}")
        return self.queue.empty()


    def close(self):
        """
        Cleans up resources by signaling the subscriber thread to terminate and
        terminating the ZeroMQ context.
        """
        print("Shutting down the DataSubscriber...")
        self._log_info("Shutting down the DataSubscriber...")
        self.context.term()
        self.sub_thread.join()
        print("DataSubscriber has been shut down.")
        self._log_info("DataSubscriber has been shut down.")

    def _log_info(self, message):
        if self._logger:
            self._logger.info(message)
        else:
            print(f"INFO: {message}")

    def _log_error(self, message):
        if self._logger:
            self._logger.error(message)
        else:
            print(f"ERROR: {message}")