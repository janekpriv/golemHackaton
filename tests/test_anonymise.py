from codesearch.anonymise import anonymise


def test_plain_function_renames_own_name_params_and_locals_in_order():
    code = (
        "def add_all(self, items, start=0):\n"
        "        total = start\n"
        "        for item in items:\n"
        "            total += item\n"
        "        return total"
    )
    assert anonymise(code) == (
        "def Func(arg_0, arg_1, arg_2=0):\n"
        "        arg_3 = arg_2\n"
        "        for arg_4 in arg_1:\n"
        "            arg_3 += arg_4\n"
        "        return arg_3"
    )


def test_own_name_becomes_func_in_recursion_and_attribute_calls_but_args_never_follow_a_dot():
    code = (
        "def show(fig, depth):\n"
        "    if depth:\n"
        "        return show(fig, depth - 1)\n"
        "    fig.depth = depth\n"
        "    plt.show(block=fig)"
    )
    assert anonymise(code) == (
        "def Func(arg_0, arg_1):\n"
        "    if arg_1:\n"
        "        return Func(arg_0, arg_1 - 1)\n"
        "    arg_0.depth = arg_1\n"
        "    plt.Func(block=arg_0)"
    )


def test_strings_comprehension_with_and_except_names_are_left_alone():
    code = (
        "def load(path):\n"
        "    with open(path) as f:\n"
        "        rows = [x for x in f]\n"
        "    try:\n"
        "        return 'path ' + rows\n"
        "    except IOError as e:\n"
        "        raise"
    )
    assert anonymise(code) == (
        "def Func(arg_0):\n"
        "    with open(arg_0) as f:\n"
        "        arg_1 = [x for x in f]\n"
        "    try:\n"
        "        return 'path ' + arg_1\n"
        "    except IOError as e:\n"
        "        raise"
    )


def test_nested_def_params_are_renamed_but_its_name_and_lambda_params_are_not():
    code = (
        "def reproject(geom, crs):\n"
        "    def _inner(shape, scale):\n"
        "        out = shape * scale\n"
        "        return out\n"
        "    key = lambda g: g.area\n"
        "    return _inner(geom, crs)"
    )
    assert anonymise(code) == (
        "def Func(arg_0, arg_1):\n"
        "    def _inner(arg_2, arg_3):\n"
        "        arg_4 = arg_2 * arg_3\n"
        "        return arg_4\n"
        "    arg_5 = lambda g: g.area\n"
        "    return _inner(arg_0, arg_1)"
    )


def test_python2_function_falls_back_without_ast():
    code = (
        "def report(self, items, verbose=False):\n"
        "        count = len(items)\n"
        "        for name, value in items:\n"
        "            print name, value\n"
        "        try:\n"
        "            self.report(count)\n"
        "        except ValueError, e:\n"
        "            print >>sys.stderr, 'count', count"
    )
    assert anonymise(code) == (
        "def Func(arg_0, arg_1, arg_2=False):\n"
        "        arg_3 = len(arg_1)\n"
        "        for arg_4, arg_5 in arg_1:\n"
        "            print arg_4, arg_5\n"
        "        try:\n"
        "            arg_0.Func(arg_3)\n"
        "        except ValueError, e:\n"
        "            print >>sys.stderr, 'count', arg_3"
    )


def test_subscript_index_in_an_assignment_target_is_not_a_binding():
    code = "def put(self, value):\n    self.index[id] = value"
    assert anonymise(code) == "def Func(arg_0, arg_1):\n    arg_0.index[id] = arg_1"


def test_python2_one_line_if_binds_only_the_name_after_the_colon():
    code = (
        "def pick(cls=True):\n"
        "    if cls is True: cls = DEFAULT\n"
        "    print cls"
    )
    assert anonymise(code) == (
        "def Func(arg_0=True):\n"
        "    if arg_0 is True: arg_0 = DEFAULT\n"
        "    print arg_0"
    )


def test_names_in_defaults_and_annotations_of_the_header_are_renamed_like_dev():
    code = (
        "def digest(algo=enums.SHA_256, data: bytes = b''):\n"
        "    return enums.hash(algo, data)"
    )
    assert anonymise(code) == (
        "def Func(arg_0=arg_1.SHA_256, arg_2: arg_3 = b''):\n"
        "    return arg_1.hash(arg_0, arg_2)"
    )


def test_a_parameter_named_like_the_function_stays_func_but_uses_up_its_number_like_dev():
    code = "def name(self, name, default=None):\n    return name or default"
    assert anonymise(code) == "def Func(arg_0, Func, arg_2=None):\n    return Func or arg_2"


def test_own_name_is_replaced_as_a_raw_substring_after_args_like_dev():
    code = (
        "def load(path):\n"
        "    loaded = self._load_raw(path, mode='load')\n"
        "    return loaded.loads()"
    )
    assert anonymise(code) == (
        "def Func(arg_0):\n"
        "    arg_1 = self._Func_raw(arg_0, mode='Func')\n"
        "    return arg_1.Funcs()"
    )
