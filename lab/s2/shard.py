import zlib


def shard_key(parcel_id: str) -> str:
    # khóa theo từng kiện: phân tán đều (theo kho thì kho lớn dồn vào một worker)
    return parcel_id


def shard_of(key: str, n: int) -> int:
    # crc32 ổn định giữa các process; hash() của str bị ngẫu nhiên hóa mỗi process (PYTHONHASHSEED)
    return zlib.crc32(key.encode()) % n