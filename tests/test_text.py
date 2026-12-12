from codesearch.text import tokenize


def test_camel_case_is_split_into_lowercase_words():
    assert tokenize("getHTTPResponseCode") == ["get", "http", "response", "code"]


def test_snake_case_and_digits_are_split():
    assert tokenize("parse_xml2json") == ["parse", "xml", "2", "json"]


def test_func_and_arg_placeholders_are_neutralised():
    assert tokenize("def Func(arg_0, arg_12=None):") == ["def", "none"]


def test_func_inside_attribute_call_keeps_the_receiver():
    assert tokenize("plt.Func(arg_3)") == ["plt"]


def test_query_text_uses_the_same_vocabulary_as_code():
    assert tokenize("Returns the JSON-encoded userName.") == ["returns", "the", "json", "encoded", "user", "name"]


def test_func_behind_an_underscore_prefix_is_neutralised():
    assert tokenize("self._Func(arg_0, _arg_1)") == ["self"]
