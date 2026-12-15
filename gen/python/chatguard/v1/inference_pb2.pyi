from google.protobuf.internal import containers as _containers
from google.protobuf.internal import enum_type_wrapper as _enum_type_wrapper
from google.protobuf import descriptor as _descriptor
from google.protobuf import message as _message
from collections.abc import Iterable as _Iterable, Mapping as _Mapping
from typing import ClassVar as _ClassVar, Optional as _Optional, Union as _Union

DESCRIPTOR: _descriptor.FileDescriptor

class ModelFamily(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    MODEL_FAMILY_UNSPECIFIED: _ClassVar[ModelFamily]
    MODEL_FAMILY_TFIDF_LINEAR: _ClassVar[ModelFamily]
    MODEL_FAMILY_RUBERT_TINY2: _ClassVar[ModelFamily]
MODEL_FAMILY_UNSPECIFIED: ModelFamily
MODEL_FAMILY_TFIDF_LINEAR: ModelFamily
MODEL_FAMILY_RUBERT_TINY2: ModelFamily

class ClassifyBatchRequest(_message.Message):
    __slots__ = ("items", "model_id")
    ITEMS_FIELD_NUMBER: _ClassVar[int]
    MODEL_ID_FIELD_NUMBER: _ClassVar[int]
    items: _containers.RepeatedCompositeFieldContainer[Item]
    model_id: str
    def __init__(self, items: _Optional[_Iterable[_Union[Item, _Mapping]]] = ..., model_id: _Optional[str] = ...) -> None: ...

class Item(_message.Message):
    __slots__ = ("id", "text")
    ID_FIELD_NUMBER: _ClassVar[int]
    TEXT_FIELD_NUMBER: _ClassVar[int]
    id: str
    text: str
    def __init__(self, id: _Optional[str] = ..., text: _Optional[str] = ...) -> None: ...

class ClassifyBatchResponse(_message.Message):
    __slots__ = ("predictions", "model_id", "inference_micros")
    PREDICTIONS_FIELD_NUMBER: _ClassVar[int]
    MODEL_ID_FIELD_NUMBER: _ClassVar[int]
    INFERENCE_MICROS_FIELD_NUMBER: _ClassVar[int]
    predictions: _containers.RepeatedCompositeFieldContainer[Prediction]
    model_id: str
    inference_micros: int
    def __init__(self, predictions: _Optional[_Iterable[_Union[Prediction, _Mapping]]] = ..., model_id: _Optional[str] = ..., inference_micros: _Optional[int] = ...) -> None: ...

class Prediction(_message.Message):
    __slots__ = ("id", "obscenity", "insult", "threat")
    ID_FIELD_NUMBER: _ClassVar[int]
    OBSCENITY_FIELD_NUMBER: _ClassVar[int]
    INSULT_FIELD_NUMBER: _ClassVar[int]
    THREAT_FIELD_NUMBER: _ClassVar[int]
    id: str
    obscenity: float
    insult: float
    threat: float
    def __init__(self, id: _Optional[str] = ..., obscenity: _Optional[float] = ..., insult: _Optional[float] = ..., threat: _Optional[float] = ...) -> None: ...

class GetModelInfoRequest(_message.Message):
    __slots__ = ()
    def __init__(self) -> None: ...

class ModelInfo(_message.Message):
    __slots__ = ("model_id", "family", "normalizer_version", "max_batch_size", "max_text_bytes", "train_data_sha256")
    MODEL_ID_FIELD_NUMBER: _ClassVar[int]
    FAMILY_FIELD_NUMBER: _ClassVar[int]
    NORMALIZER_VERSION_FIELD_NUMBER: _ClassVar[int]
    MAX_BATCH_SIZE_FIELD_NUMBER: _ClassVar[int]
    MAX_TEXT_BYTES_FIELD_NUMBER: _ClassVar[int]
    TRAIN_DATA_SHA256_FIELD_NUMBER: _ClassVar[int]
    model_id: str
    family: ModelFamily
    normalizer_version: str
    max_batch_size: int
    max_text_bytes: int
    train_data_sha256: str
    def __init__(self, model_id: _Optional[str] = ..., family: _Optional[_Union[ModelFamily, str]] = ..., normalizer_version: _Optional[str] = ..., max_batch_size: _Optional[int] = ..., max_text_bytes: _Optional[int] = ..., train_data_sha256: _Optional[str] = ...) -> None: ...
