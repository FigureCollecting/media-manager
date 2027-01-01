"""The picture store: a small gRPC service that keeps clean copies of a tenant's pictures (media.pictures.v1).

    identity  who is calling: the mesh's header through one exact map
    desk      who may work on an id now: one put at a time, and a delete beats a put (in memory, so ONE replica)
    bucket    the four S3 calls it uses
    store     put, get, delete, list and sweep over the bucket, with the manifest as commit mark
    service   the four calls of the contract, their statuses and their log line
    server    the process: configuration, gRPC, health, the hourly sweep

It has no database, and shares only the picture step (app.pictures) and the log shape (app.telemetry) with the
rest of the repo.
"""
