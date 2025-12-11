import datetime as dtm
import logging
import os


def build_logger(log_folder_path: str, component_name: str, log_level=logging.INFO):
    os.makedirs(log_folder_path, exist_ok=True)
    print(f"Logging to folder: {log_folder_path}")
    log_writer = logging.getLogger(component_name)

    fhandler = logging.FileHandler(
        filename=os.path.join(log_folder_path, '{:%Y-%m-%d}.{}.log'.format(dtm.datetime.now(), component_name)), mode='a')
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    fhandler.setFormatter(formatter)
    log_writer.addHandler(fhandler)
    log_writer.setLevel(log_level)
    log_writer.info("Logging has started")

    return log_writer