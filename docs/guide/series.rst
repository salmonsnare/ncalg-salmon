Series, Hopf algebras, cohomology, and growth
=============================================

A truncated series records terms up to a chosen degree and discards the
rest after every product. The exponential of a single generator is the
ordinary series ``sum x^n / n!``. When two generators fail to commute, the
product of exponentials is no longer the exponential of the sum, and the
Baker–Campbell–Hausdorff series records the correction. In the Heisenberg
algebra that correction stops at the central term ``Z/2``.

:class:`~ncalg.series.NCSeries` is a noncommutative polynomial truncated at a
fixed degree. The exponential, logarithm, geometric series, and inverse are
computed in the free algebra and reduced at the end when a quotient is
supplied. The Baker–Campbell–Hausdorff series of ``X`` and ``Y`` in the
Heisenberg algebra begins ``X + Y + Z/2``.

.. literalinclude:: ../examples/series.py
   :language: python
   :start-after: # docs:example series
   :end-before: # docs:end series

Hopf structure and Hochschild cohomology
----------------------------------------

On the free algebra every generator is primitive:

.. math::

   \Delta(x) = x \otimes 1 + 1 \otimes x, \qquad
   \varepsilon(x) = 0, \qquad
   S(x) = -x.

:func:`~ncalg.hopf.check_coassociativity` and
:func:`~ncalg.hopf.check_antipode_axiom` test those identities.
:func:`~ncalg.hochschild.hochschild_h0` returns a basis of the truncated
centre. Degrees 1 and 2 are outer derivations and infinitesimal deformations,
up to a length bound.

Universal derivations and growth
--------------------------------

The universal derivation sends a word to a sum of 1-forms, one for each
letter. :func:`~ncalg.growth.hilbert_series` counts normal words by degree,
and :func:`~ncalg.growth.gk_dimension` estimates the Gelfand–Kirillov
dimension from the cumulative growth. The first Weyl algebra has GK
dimension 2.

.. literalinclude:: ../examples/series.py
   :language: python
   :start-after: # docs:example hopf-growth
   :end-before: # docs:end hopf-growth

See :doc:`../api/series`, :doc:`../api/hopf`, :doc:`../api/hochschild`,
:doc:`../api/forms`, and :doc:`../api/growth`.
