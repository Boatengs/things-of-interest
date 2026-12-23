# Privacy

Things of Interest uses public camera feeds, which show people who did not choose to be recorded. The project is designed to learn as little about any individual as possible.

## What it does

- Detects objects and names their class, such as "person", "car" or "dog".
- Follows an object only within one camera's view, under a number that means nothing outside that view, for as long as it takes to count it.
- Keeps counts: how many of each class crossed a line, entered a zone or were present.

## What it does not do

- It does not recognize faces or identify anyone.
- It does not read license plates.
- It does not follow a person or vehicle from one camera to another.
- It does not store video. Frames are processed and discarded. The only frames kept are the ones hand labeled for the test set, and those are not published.

## Feeds

Each camera feed is checked for its terms of use before any frame is collected, and a feed is dropped if its terms do not allow this use.
