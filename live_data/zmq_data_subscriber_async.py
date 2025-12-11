import json
import sys
import asyncio
import traceback

import msgpack
import zstandard as zstd
import zmq
import zmq.asyncio


SERVER_PUBLIC_KEY_FILE = "server_public.key"


class ZMQDataSubscriberAsync:
    def __init__(self, logger, address, max_len, recv_timeout=None, pk_file_path=SERVER_PUBLIC_KEY_FILE,
                 data_is_compressed=False):
        self._logger = logger
        self._max_len = max_len
        self.context = zmq.asyncio.Context()
        self._address = address
        self._recv_timeout = recv_timeout
        self._data_is_compressed = data_is_compressed
        self._keep_running = True

        # Load server public key
        try:
            with open(pk_file_path, "r") as f:
                self.server_public = f.read().strip().encode()
                #print(f"Loaded server public key: {self.server_public}")
        except FileNotFoundError:
            print(f"Error: {pk_file_path=} not found. Ensure the publisher has generated it.")
            sys.exit(1)

        # Generate client CURVE keypair
        self.client_public, self.client_secret = zmq.curve_keypair()
        self._log_info("Generated new CURVE keypair.")

        self.queue = asyncio.Queue()

        self._log_info("Starting the subscriber...")
        # start task asynchronously in current loop
        asyncio.create_task(self._subscribe(address))

        self._log_info("Subscriber started.")
        self._log_info(f"Your public key: {self.client_public.decode()}")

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

    async def _subscribe(self, address):
        """
        Async method that sets up the SUB socket with CURVE security and listens for incoming messages.
        Received messages are pushed to the queue.
        """
        try:
            # Setup SUB socket with CURVE security
            sub_socket = self.context.socket(zmq.SUB)
            print(f"Connecting to {address}...")
            sub_socket.curve_publickey = self.client_public
            sub_socket.curve_secretkey = self.client_secret
            sub_socket.curve_serverkey = self.server_public
            sub_socket.connect(address)
            sub_socket.setsockopt_string(zmq.SUBSCRIBE, "")
            self._log_info(f"Subscriber connected to {address}.")
        except Exception as e:
            print(f"An error occurred in the subscriber setup: {e}")
            self._log_error(f"An error occurred in the subscriber setup: {e}")
            return

        try:
            while self._keep_running:
                #string_data = await self._recv_string(sub_socket)
                raw_data = await self._recv_bytes(sub_socket)
                self._log_info(f"zmq received msg len={len(raw_data)}")
                if not raw_data:
                    continue

                if len(raw_data) > self._max_len:
                    self._log_error(f"Received message is too long: {len(raw_data)}")
                    continue

                try:
                    if self._data_is_compressed:
                        decompressed = zstd.ZstdDecompressor().decompress(raw_data)
                        recv_data = msgpack.unpackb(decompressed, strict_map_key=False)
                    else:
                        recv_data = json.loads(raw_data.decode("utf-8"))
                except Exception as e:
                    self._log_error(f"Error processing received data: {e}")
                    self._log_error(f"Received data: {raw_data}")
                    exception_stack_trace = traceback.format_exc()
                    self._log_error(f"Subscriber stack trace: {exception_stack_trace}")
                    continue
                await self.queue.put(recv_data)
        except Exception as e:
            self._log_error(f"An error occurred in the subscriber: {e}")
            exception_stack_trace = traceback.format_exc()
            self._log_error(f"Subscriber stack trace: {exception_stack_trace}")
        finally:
            sub_socket.close()
            print("SUB socket closed.")
            self._log_info("Subscriber socket closed.")

    async def get_data(self):
        try:
            if self._recv_timeout is None:
                return await self.queue.get()
            else:
                return await asyncio.wait_for(self.queue.get(), timeout=self._recv_timeout)
        except asyncio.TimeoutError:
            self._log_info("ZMQDataSubscriber: timeout occurred while waiting for data from queue.")
            return ""

    def is_empty(self):
        return self.queue.empty()

    async def _recv_string(self, socket) -> str:
        try:
            if self._recv_timeout is None:
                return await socket.recv_string()
            else:
                return await asyncio.wait_for(socket.recv_string(), timeout=self._recv_timeout)
        except asyncio.TimeoutError:
            self._log_info("ZMQDataSubscriber: timeout occurred while waiting for message.")
            return ""

    async def _recv_bytes(self, socket) -> bytes:
        try:
            if self._recv_timeout is None:
                return await socket.recv()
            else:
                return await asyncio.wait_for(socket.recv(), timeout=self._recv_timeout)
        except asyncio.TimeoutError:
            self._log_info("ZMQDataSubscriber: timeout occurred while waiting for message.")
            return b""

    async def close(self):
        """
        Cleans up resources by terminating the ZeroMQ context.
        """
        print("Shutting down the DataSubscriber...")
        self._log_info("Shutting down the DataSubscriber...")
        self.context.term()
        print("DataSubscriber has been shut down.")
        self._log_info("DataSubscriber has been shut down.")

    def graceful_close(self):
        self._log_info("ZMQDataSubscriber: Graceful close called")
        self._keep_running = False