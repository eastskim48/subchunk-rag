CASS
====

.. autoclass:: cass.CASS

   Use :meth:`~cass.CASS.load` to open a datastore built by
   :class:`~cass.CASSBuilder`.

   :param artifact_dir: Path to the ``cass/`` directory inside a datastore.
      When set, CASS opens the Chroma search index referenced by the store
      metadata. Pass ``None`` to supply a retriever directly.
   :param retriever: Search backend to use when ``artifact_dir`` is ``None``.
   :param compressor: Optional compressor instance. A store-backed instance
      creates its compressor on the first compressed query when this
      argument is omitted.
   :raises ValueError: If neither a representation directory nor a retriever
      is supplied.

Opening a datastore
-------------------

.. automethod:: cass.CASS.load

   :param datastore_dir: Root of a completed datastore. Use the same root
      passed to :class:`~cass.CASSBuilder`.
   :returns: A CASS instance using the representation store at ``cass/``
      and its paired search index.

Retrieval and compression
-------------------------

.. automethod:: cass.CASS.retrieve_batch

   :param queries: A sequence of nonblank query strings.
   :param top_k: Positive integer specifying how many chunks to request
      per query.
   :returns: One list of retrieval chunks per query, in input order.
      Each chunk's ``text`` contains the stored retrieval text.

.. automethod:: cass.CASS.compress_batch

   :param queries: Queries in the same order as ``retrieved``.
   :param retrieved: One list of chunks per query, as returned by
      :meth:`~cass.CASS.retrieve_batch`.
   :param token_budget: Positive integer limiting selected context for
      each query. Selection uses the stored token counts for the generation
      model tokenizer recorded in the datastore.
   :returns: One list of chunks per query, with selected passages
      available as ``chunk.cacheables``. Read each passage's ``text``
      for its selected content.
   :raises ValueError: If the batch lengths differ, the budget is invalid,
      or a nonempty batch has neither a representation store nor a
      supplied compressor.

.. automethod:: cass.CASS.search

   Retrieve and optionally compress chunks for one query.

   :param query: A nonblank query string.
   :param top_k: Positive integer specifying how many chunks to request.
   :param token_budget: Positive context budget for compression. With
      ``None``, each chunk's full text is used as its passage.
   :returns: A list of chunks with prompt passages in ``chunk.cacheables``.

.. automethod:: cass.CASS.search_batch

   Run :meth:`~cass.CASS.search` for multiple queries in one batch.

   :param queries: A sequence of nonblank query strings.
   :param top_k: Positive integer specifying how many chunks to request
      per query.
   :param token_budget: Context budget applied independently to each query.
      With ``None``, each chunk's full text is used as its passage.
   :returns: One list of chunks per query, in input order.

Context formatting
------------------

.. automethod:: cass.CASS.retrieve_context

   :param query: Query to include in the prompt.
   :param top_k: Number of chunks to request when CASS performs retrieval.
   :param token_budget: Positive integer for passage selection. With
      ``None``, the prompt uses full retrieval chunks.
   :param template: ``"chat"`` returns system and user messages.
      ``"raw"`` returns a single prompt string.
   :param retrieved: Optional chunks for this query. When supplied, CASS
      uses them directly and ``top_k`` has no effect.
   :param system_prompt: Instruction text to include in the prompt.
   :returns: A :class:`~cass.CASSContext` containing the passages and
      generation input.
   :raises ValueError: If ``template`` is invalid.

   .. code-block:: python

      from cass import CASS

      store = CASS.load(datastore_dir)
      context = store.retrieve_context(question, top_k=20, token_budget=1000)
      messages = context.message

Generation
----------

.. automethod:: cass.CASS.prepare_vllm

   Render prompts with the datastore tokenizer's chat template and
   tokenize the complete inputs for the vLLM generation engine.

   :param queries: Queries in the desired output order.
   :param chunks_by_query: Optional preselected chunks, one list per query.
      When supplied, leave ``token_budget`` unset.
   :param top_k: Number of chunks to request if CASS retrieves the context.
   :param token_budget: Optional per-query context budget if CASS selects
      the context.
   :returns: A list of :class:`~cass.cass.PreparedQuery` objects, one per
      query. Their ``prompt`` dictionaries can be passed to vLLM.

.. automethod:: cass.CASS.answer_batch

   :param queries: Queries in the desired output order.
   :param llm: A vLLM generation instance using the tokenizer recorded
      in the datastore.
   :param sampling_params: vLLM sampling parameters configured for one
      completion per query.
   :param chunks_by_query: Optional preselected chunks, one list per query.
      When supplied, leave ``token_budget`` unset.
   :param top_k: Number of chunks to request if CASS retrieves the context.
   :param token_budget: Optional per-query context budget if CASS selects
      the context.
   :returns: A list of :class:`~cass.cass.Answer` objects in query order.
   :raises ValueError: If vLLM does not return exactly one completion
      for each query.

.. automethod:: cass.CASS.answer

   Generate one answer using the same settings as :meth:`~cass.CASS.answer_batch`.

   :param query: Query to answer.
   :param llm: A vLLM generation instance using the datastore tokenizer.
   :param sampling_params: vLLM sampling parameters for one completion.
   :param chunks: Optional preselected chunks for this query. When
      supplied, leave ``token_budget`` unset.
   :param top_k: Number of chunks to request if CASS retrieves the context.
   :param token_budget: Optional budget if CASS selects the context.
   :returns: The :class:`~cass.cass.Answer` for the query.

Result types
------------

.. autoclass:: cass.CASSContext

   :ivar chunks: Selected passages as a list of strings.
   :ivar context: Nonblank passages joined with blank lines.
   :ivar message: Chat message dictionaries or a raw prompt string,
      according to the requested template.
   :ivar query: Original query string.

.. autoclass:: cass.cass.PreparedQuery

   :ivar query: Original query string.
   :ivar chunks: Chunks used to assemble the prompt.
   :ivar prompt_token_ids: Token identifiers for the complete prompt.

   .. autoattribute:: cass.cass.PreparedQuery.prompt

      Dictionary containing ``prompt_token_ids`` in the format accepted
      by vLLM.

.. autoclass:: cass.cass.Answer

   :ivar request: The :class:`~cass.cass.PreparedQuery` passed to generation.
   :ivar text: Cleaned completion text.
   :ivar generated_token_count: Number of token identifiers returned
      for the completion.
