import pytest

from ml_utils.components import SwiGLUMLP
from ml_utils.components.wrapper.base import Wrapper


class MockWrapper(Wrapper):
    """A concrete Wrapper for testing purposes."""

    def forward(self, x, *args, **kwargs):
        return self.wrapped_component(x, *args, **kwargs)


class TestWrapper:
    """Test suite for `Wrapper`'s (deliberately non-magic) attribute contract."""

    def test_wrapper_initialization(self):
        mock_component = SwiGLUMLP(10)
        wrapper = MockWrapper(mock_component)
        assert wrapper.wrapped_component is mock_component
        assert wrapper.in_features == 10
        assert wrapper.out_features == 10

    def test_wrapped_component_is_a_normal_attribute(self):
        """wrapped_component is a plain, directly settable/gettable submodule
        attribute - no reflection magic is involved in accessing it.
        """
        component_a = SwiGLUMLP(10)
        component_b = SwiGLUMLP(10)
        wrapper = MockWrapper(component_a)
        assert wrapper.wrapped_component is component_a

        wrapper.wrapped_component = component_b
        assert wrapper.wrapped_component is component_b

    def test_undeclared_attribute_raises_normally(self):
        """Accessing an attribute not explicitly declared on the wrapper raises a
        normal AttributeError - it does not silently fall through to the wrapped
        component.
        """
        mock_component = SwiGLUMLP(10)
        # Module.__setattr__'s stub is overly strict about non-Tensor/Module
        # attributes, which is legal at runtime.
        mock_component.some_attribute = "on wrapped"  # type: ignore[assignment]
        wrapper = MockWrapper(mock_component)

        with pytest.raises(AttributeError):
            _ = wrapper.some_attribute

    def test_setting_undeclared_attribute_does_not_reach_wrapped_component(self):
        """Setting an attribute on the wrapper sets it on the wrapper itself - it
        does not silently redirect to the wrapped component.
        """
        mock_component = SwiGLUMLP(10)
        wrapper = MockWrapper(mock_component)

        wrapper.new_attribute = "on wrapper"  # type: ignore[assignment]
        assert wrapper.new_attribute == "on wrapper"
        assert not hasattr(mock_component, "new_attribute")

    def test_forward_abstract(self):
        """Wrapper cannot be instantiated directly - forward is abstract."""
        mock_component = SwiGLUMLP(10)
        with pytest.raises(TypeError):
            Wrapper(mock_component)  # type: ignore[abstract]
