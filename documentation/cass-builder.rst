CASSBuilder
===========

.. autoclass:: cass.CASSBuilder

   :param root_dir: Datastore root. Use a new path for :meth:`~cass.CASSBuilder.build`
      or an existing compatible root for :meth:`~cass.CASSBuilder.add_document`.
   :param tokenizer_name: Model tokenizer for retrieval chunk sizing and
      the stored prompt token counts.
   :param retrievable_chunk_size: Size limit for a retrieval chunk, in
      tokens from ``tokenizer_name``.
   :param context_budget: Size of the surrounding text window used by
      LateOn when encoding subchunks, in LateOn tokens. The value must be
      positive and smaller than ``retrievable_chunk_size``.
   :param db_batch_size: Positive number of retrieval chunks to write per
      search index batch.
   :param encoding_batch_size: Positive batch size for computing LateOn
      token representations.
   :param num_centroids: Number of cluster centers used to compress the
      stored representations. With ``None``, the build derives the number
      from the available token representations.
   :param device: Device string used for LateOn encoding and representation
      compression. The Chroma embedding device is configured separately.

Building a datastore
--------------------

.. automethod:: cass.CASSBuilder.build

   :param documents: Iterable of one or more :class:`~cass.Document` objects
      with nonblank text. Explicit identifiers must be unique when supplied.
   :param total_documents: Optional count for the progress display. The
      builder obtains it from ``len(documents)`` for a sized collection.
   :returns: Path to the resulting ``cass/`` directory. The datastore
      root also contains ``db/``, the paired search index.
   :raises FileExistsError: If the datastore root already exists.
   :raises ValueError: If the iterable is empty, a document has invalid
      text, or an explicit identifier duplicates another document.

   Pass the parent of the returned path to :meth:`cass.CASS.load`.

   .. code-block:: python

      from cass import CASSBuilder, Document

      documents = (Document(text=text, id=doc_id) for doc_id, text in records)
      artifact_dir = CASSBuilder(root_dir).build(documents)

Appending a document
--------------------

.. automethod:: cass.CASSBuilder.add_document

   Append to a completed store using its recorded splitting and representation
   settings. Pause readers during the append and reopen them afterwards.

   :param document: A :class:`~cass.Document` with nonblank text. An
      explicit identifier must be unique within the existing datastore.
   :returns: The document's supplied or generated identifier.
   :raises ValueError: If the store settings are incompatible or the
      document's identifier or text is invalid.

Document type
-------------

.. autoclass:: cass.Document

   :param text: Source text to index and split into passages.
   :param id: Optional stable document identifier. The builder generates an
      identifier when this field is ``None`` or an empty string.
